"""Preflight checks for the calibration training code."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from examples.study.calibration.data import Dataset
from examples.study.calibration.metrics import brier_score
from examples.study.calibration.model import build_model
from examples.study.calibration.train import _loss_parts
from gepa.oa.study.preflight import CheckResult, HookAdapter, PreflightCheck

INITIAL_LOSS_TOLERANCE = 0.2
PROBE_STEPS = 3
DECREASE_STEPS = 25


def _batch(data: Dataset, size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a fixed batch from the fit split."""
    return data.fit_ids[:size], data.fit_labels[:size]


def initial_loss(data: Dataset) -> CheckResult:
    """Check that the untrained model is near uniform over four classes."""
    model = build_model(len(data.stoi) + 2, data.fit_ids.size(1), 0)
    ids, labels = _batch(data)
    with torch.no_grad():
        loss = float(nn.functional.cross_entropy(model(ids), labels))
    expected = math.log(4.0)
    passed = abs(loss - expected) <= INITIAL_LOSS_TOLERANCE
    return CheckResult(passed, f"initial cross-entropy {loss:.4f}, expected about {expected:.4f}")


def brier_manual() -> CheckResult:
    """Check the Brier implementation on uniform and one-hot predictions."""
    uniform = torch.full((1, 4), 0.25)
    one_hot = nn.functional.one_hot(torch.tensor([0]), 4).float()
    labels = torch.tensor([0])
    uniform_brier = brier_score(uniform, labels)
    perfect = brier_score(one_hot, labels)
    passed = abs(uniform_brier - 0.75) < 1e-6 and perfect == 0.0
    return CheckResult(passed, f"uniform Brier {uniform_brier:.4f}, perfect Brier {perfect:.4f}")


def training_loss_identity() -> CheckResult:
    """Check that the training loss is exactly CE plus weight times Brier."""
    logits = torch.tensor([[2.0, 0.5, -0.5, 0.0], [0.1, 0.2, 1.5, -1.0]])
    labels = torch.tensor([0, 2])
    weight = 0.5
    cross_entropy = nn.functional.cross_entropy(logits, labels)
    expected = cross_entropy + weight * brier_score(torch.softmax(logits, dim=1), labels)
    candidate = {"ce_weight": 1.0, "brier_weight": weight, "label_smoothing": 0.0}
    composed = _loss_parts(logits, labels, candidate)
    without = _loss_parts(logits, labels, {**candidate, "brier_weight": 0.0})
    on_logits = cross_entropy + weight * brier_score(logits, labels)
    passed = torch.allclose(composed, expected) and torch.allclose(without, cross_entropy)
    passed = passed and not torch.allclose(composed, on_logits)
    return CheckResult(
        passed,
        f"CE {float(cross_entropy):.4f}, CE+{weight:g}Brier {float(composed):.4f}, "
        f"expected {float(expected):.4f}, logits-only Brier {float(on_logits):.4f}",
    )


def finite_gradients(data: Dataset) -> CheckResult:
    """Check the first few gradient steps for non-finite values."""
    model = build_model(len(data.stoi) + 2, data.fit_ids.size(1), 0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ids, labels = _batch(data)
    for _ in range(PROBE_STEPS):
        loss = nn.functional.cross_entropy(model(ids), labels)
        optimizer.zero_grad()
        loss.backward()
        for parameter in model.parameters():
            if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
                return CheckResult(False, "a gradient contained a non-finite value")
        optimizer.step()
    return CheckResult(True, f"{PROBE_STEPS} gradient steps were finite")


def loss_decreases(data: Dataset) -> CheckResult:
    """Check that a fixed batch can be fit below its initial loss."""
    model = build_model(len(data.stoi) + 2, data.fit_ids.size(1), 0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    ids, labels = _batch(data, 64)
    first = 0.0
    last = 0.0
    for step in range(DECREASE_STEPS):
        loss = nn.functional.cross_entropy(model(ids), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 0:
            first = float(loss.detach())
        last = float(loss.detach())
    return CheckResult(last < first * 0.95, f"loss moved from {first:.4f} to {last:.4f} in {DECREASE_STEPS} steps")


def deterministic_probe(data: Dataset) -> CheckResult:
    """Check that two identically seeded probes return the same loss."""
    first = initial_loss(data).detail
    second = initial_loss(data).detail
    return CheckResult(
        first == second, "two identically seeded probes matched" if first == second else "probe differed"
    )


def split_disjoint(data: Dataset) -> CheckResult:
    """Check that training, search, and confirm documents do not overlap."""
    search = {item.cluster for item in data.search}
    confirm = {item.cluster for item in data.confirm}
    train = set(data.traiseeds)
    overlap = sorted((search & confirm) | (search & train) | (confirm & train))
    return CheckResult(not overlap, f"overlapping documents: {overlap[:3]}" if overlap else "no document overlap")


def label_range(data: Dataset) -> CheckResult:
    """Check that every frozen label is one of the four study classes."""
    labels = {int(item.label) for item in (*data.search, *data.confirm)}
    passed = labels <= {0, 1, 2, 3}
    return CheckResult(passed, f"evaluation labels are {sorted(labels)}")


def adapter_check(name: str, adapter: HookAdapter, hook: str) -> PreflightCheck:
    """Turn one adapter hook into a named preflight check."""

    def check(candidate: Any, context: Any) -> CheckResult:
        """Run the named adapter hook as a preflight check."""
        del candidate, context
        try:
            return adapter.call(hook)
        except Exception as exc:
            return CheckResult(False, f"{hook} raised {type(exc).__name__}: {exc}")

    return PreflightCheck(name, check)


def calibration_preflight(data: Dataset) -> tuple[PreflightCheck, ...]:
    """Return the checks a calibration study runs before every rung."""
    adapter = HookAdapter(
        {
            "initial_loss": lambda: initial_loss(data),
            "brier_manual": brier_manual,
            "training_loss_identity": training_loss_identity,
            "finite_gradients": lambda: finite_gradients(data),
            "loss_decreases": lambda: loss_decreases(data),
            "deterministic_probe": lambda: deterministic_probe(data),
            "split_disjoint": lambda: split_disjoint(data),
            "label_range": lambda: label_range(data),
        }
    )
    return (
        adapter_check("calibration: initial loss", adapter, "initial_loss"),
        adapter_check("calibration: Brier implementation", adapter, "brier_manual"),
        adapter_check("calibration: training loss identity", adapter, "training_loss_identity"),
        adapter_check("calibration: finite gradients", adapter, "finite_gradients"),
        adapter_check("calibration: loss decreases", adapter, "loss_decreases"),
        adapter_check("calibration: deterministic probe", adapter, "deterministic_probe"),
        adapter_check("calibration: train/eval disjoint", adapter, "split_disjoint"),
        adapter_check("calibration: label range", adapter, "label_range"),
    )
