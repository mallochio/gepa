"""Defaults and data checks for a DSPy study plan."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from gepa.adapters.dspy_study.arms import Arm, stable_config
from gepa.oa.study import Claim, Ladder, PreflightCheck, RunContext, Rung, Splits
from gepa.oa.study.fingerprint import canonical_json
from gepa.oa.study.preflight import CheckResult, FingerprintedCheck

__all__ = [
    "arm_label",
    "covering_items",
    "data_overlap",
    "default_claim",
    "default_ladder",
    "train_check",
    "validate_ladder",
]

_STREAM_LABELS = ("screen", "scale", "confirm")


def default_claim() -> Claim:
    """Return a five-point accuracy claim suitable for a first DSPy study."""
    return Claim(
        metric="score", direction="higher", smallest_effect=0.05, expected_seed_sd=0.03, covers="seeds_and_items"
    )


def covering_items(claim: Claim) -> Claim:
    """Return the claim decided by the interval that counts seeds and the choice of evaluation items.

    Every DSPy run records one score per item, so a DSPy verdict always uses that interval.
    """
    return claim if claim.covers == "seeds_and_items" else replace(claim, covers="seeds_and_items")


def _train_sizes(train_size: int) -> tuple[int, int, int]:
    """Return the three non-decreasing training sizes used by the default ladder."""
    if train_size < 6:
        raise ValueError(
            f"training set has {train_size} examples; a DSPy ladder starts at two per rung. "
            "Add training examples or pass ladder=Ladder(...)."
        )
    sizes = [max(2, round(train_size * fraction)) for fraction in (1 / 3, 2 / 3, 1.0)]
    return int(sizes[0]), int(sizes[1]), int(sizes[2])


def _rung_cost(train_size: int, examples: int, seeds: int, arms: Sequence[Arm], program: Any) -> float:
    """Estimate the model calls one seed batch spends on both arms and every evaluation."""
    per_seed = sum(arm.planned_calls(program, train_size) for arm in arms) + 2 * examples
    return float(seeds * per_seed)


def default_ladder(*, train_size: int, dev_size: int, held_out_size: int, arms: Sequence[Arm], program: Any) -> Ladder:
    """Return a screen/scale/confirm ladder over 1/3, 2/3, and all of the training set."""
    seeds = min(6, dev_size, held_out_size)
    if seeds < 2:
        raise ValueError("both evaluation splits need at least two examples")
    sizes = _train_sizes(train_size)
    rungs = []
    for label, size in zip(_STREAM_LABELS, sizes, strict=True):
        available = held_out_size if label == "confirm" else dev_size
        examples = (available // seeds) * seeds
        rungs.append(Rung(label, float(size), examples, seeds, _rung_cost(size, examples, seeds, arms, program), label))
    return Ladder(rungs=tuple(rungs), first_seed=1000)


def _item_key(item: Any) -> str:
    """Return a stable key for one training or evaluation item."""
    return canonical_json(item) if isinstance(item, Mapping) else repr(item)


def items_hash(items: Sequence[Any]) -> str:
    """Return a stable hash of a sequence of DSPy examples."""
    encoded = canonical_json([stable_config(item) for item in items])
    return hashlib.sha256(encoded.encode()).hexdigest()


def data_overlap(train: Sequence[Any], valset: Sequence[Any], splits: Splits) -> str | None:
    """Return the first overlap between compile data and evaluation data, if any."""
    train_keys = {_item_key(item) for item in train}
    val_keys = {_item_key(item) for item in valset}
    for split in (splits.dev, splits.held_out):
        keys = {_item_key(item) for item in split.items}
        overlap = sorted(train_keys & keys)
        if overlap:
            return f"training data overlaps {split.name} on {overlap[0]!r}"
        overlap = sorted(val_keys & keys)
        if overlap:
            return f"validation data overlaps {split.name} on {overlap[0]!r}"
    overlap = sorted(train_keys & val_keys)
    if overlap:
        return f"validation data overlaps training data on {overlap[0]!r}"
    return None


def train_check(train: Sequence[Any], valset: Sequence[Any], splits: Splits) -> PreflightCheck:
    """Return a check that training and validation data stay out of both evaluation splits."""

    def check(candidate: Any, context: RunContext) -> CheckResult:
        """Return whether the compile data and evaluation data are disjoint."""
        del candidate, context
        problem = data_overlap(train, valset, splits)
        return CheckResult(problem is None, problem or "training, validation, and evaluation data are disjoint")

    config = {
        "train": items_hash(train),
        "valset": items_hash(valset),
        "dev": splits.dev.fingerprint,
        "held_out": splits.held_out.fingerprint,
    }
    return PreflightCheck("dspy: data disjoint", FingerprintedCheck(check, config))


def validate_ladder(ladder: Ladder, train_size: int, dev_size: int, held_out_size: int) -> None:
    """Reject rungs that ask for more training or evaluation data than the study has."""
    for rung in ladder.rungs:
        size = int(rung.scale)
        if size != rung.scale or size < 2:
            raise ValueError(f"rung {rung.label!r} scale is the training-set size; got {rung.scale:g}, need an integer")
        if size > train_size:
            raise ValueError(f"rung {rung.label!r} compiles on {size} examples but train has {train_size}")
        available = held_out_size if rung.role == "confirm" else dev_size
        if rung.examples > available:
            raise ValueError(
                f"rung {rung.label!r} evaluates {rung.examples} examples but its split has {available}; "
                "lower examples or add evaluation data"
            )


def arm_label(arm: Arm) -> str:
    """Return a short human label for one arm."""
    if arm.uncompiled:
        return "uncompiled"
    auto = getattr(arm.optimizer, "auto", None)
    suffix = f" ({auto})" if auto else ""
    return f"{type(arm.optimizer).__name__}{suffix}"
