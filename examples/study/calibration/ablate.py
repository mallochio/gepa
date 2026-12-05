"""Exploratory ablations for the CE versus CE+Brier calibration study.

These runs answer why the main effect appears, not whether it is real. They are
declared in ``EDGE_CASES.md`` before the main run, use held-out seeds that the
main study never trains on, and cannot change the main verdict.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import torch
from torch import nn

from examples.study.calibration.data import Dataset, Item, get_data
from examples.study.calibration.metrics import evaluate
from examples.study.calibration.train import predict_logits, train_model
from gepa.oa.study import paired_t_test

STEPS = 900
SEEDS = tuple(range(2000, 2010))
ARMS: dict[str, dict[str, Any]] = {
    "ce": {"ce_weight": 1.0, "brier_weight": 0.0, "label_smoothing": 0.0},
    "ce+brier-0.25": {"ce_weight": 1.0, "brier_weight": 0.25, "label_smoothing": 0.0},
    "ce+brier-0.5": {"ce_weight": 1.0, "brier_weight": 0.5, "label_smoothing": 0.0},
    "ce+brier-0.75": {"ce_weight": 1.0, "brier_weight": 0.75, "label_smoothing": 0.0},
    "ce+brier-1.5": {"ce_weight": 1.0, "brier_weight": 1.5, "label_smoothing": 0.0},
    "ce+ls-0.05": {"ce_weight": 1.0, "brier_weight": 0.0, "label_smoothing": 0.05},
}


def _labels(items: tuple[Item, ...]) -> torch.Tensor:
    """Return the class labels of a tuple of evaluation items."""
    return torch.tensor([item.label for item in items], dtype=torch.long)


def _metrics(logits: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0) -> dict[str, float]:
    """Score logits at a temperature and return the study metrics."""
    return evaluate(torch.softmax(logits / temperature, dim=1), labels)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Fit one scalar temperature on the development logits by minimizing NLL."""
    log_temperature = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=50)

    def closure() -> torch.Tensor:
        """Return the development NLL at the current temperature."""
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(logits / torch.exp(log_temperature), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temperature.detach()))


def run_seed(arm: str, recipe: dict[str, Any], seed: int, data: Dataset) -> dict[str, Any]:
    """Train one ablation arm at one seed and score both frozen splits."""
    model, _ = train_model(recipe, data, STEPS, seed)
    search = tuple(data.search)
    confirm = tuple(data.confirm)
    dev_logits = predict_logits(model, search, data.stoi, data.fit_ids.size(1))
    held_logits = predict_logits(model, confirm, data.stoi, data.fit_ids.size(1))
    dev_labels = _labels(search)
    held_labels = _labels(confirm)
    temperature = fit_temperature(dev_logits, dev_labels)
    return {
        "arm": arm,
        "seed": seed,
        "dev": _metrics(dev_logits, dev_labels),
        "held_out": _metrics(held_logits, held_labels),
        "temperature": temperature,
        "held_out_temperature": _metrics(held_logits, held_labels, temperature),
    }


def run_arm(arm: str, recipe: dict[str, Any], data: Dataset) -> list[dict[str, Any]]:
    """Run every declared ablation seed for one arm."""
    rows = []
    for seed in SEEDS:
        row = run_seed(arm, recipe, seed, data)
        rows.append(row)
        print(
            f"{arm:16} seed {seed}  ece {row['held_out']['ece']:.4f}  f1 {row['held_out']['macro_f1']:.4f}", flush=True
        )
    return rows


def _summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Return the mean, SD, and count of the held-out ECE across seeds."""
    values = [row["held_out"]["ece"] for row in rows]
    return {"mean_ece": statistics.fmean(values), "sd_ece": statistics.stdev(values), "seeds": len(values)}


def compare(rows: list[dict[str, Any]], arm: str, reference: str = "ce") -> dict[str, Any]:
    """Return the paired ECE improvement of one arm over the CE reference."""
    by_seed = {(row["arm"], row["seed"]): row for row in rows}
    pairs = [(by_seed[(reference, seed)], by_seed[(arm, seed)]) for seed in SEEDS]
    base = [pair[0]["held_out"]["ece"] for pair in pairs]
    treat = [pair[1]["held_out"]["ece"] for pair in pairs]
    estimate = paired_t_test(treat, base)
    f1 = [pair[1]["held_out"]["macro_f1"] - pair[0]["held_out"]["macro_f1"] for pair in pairs]
    return {
        "arm": arm,
        "ece_effect": estimate.estimate,
        "ece_ci_low": estimate.ci_low,
        "ece_ci_high": estimate.ci_high,
        "ece_sd": estimate.unit_sd,
        "macro_f1_change": statistics.fmean(f1),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return per-arm means, paired comparisons, and temperature results."""
    arms = {
        arm: {
            **_summary([row for row in rows if row["arm"] == arm]),
            "temperature_mean": statistics.fmean(row["temperature"] for row in rows if row["arm"] == arm),
            "ece_after_temperature": statistics.fmean(
                row["held_out_temperature"]["ece"] for row in rows if row["arm"] == arm
            ),
        }
        for arm in ARMS
    }
    comparisons = {arm: compare(rows, arm) for arm in ARMS if arm != "ce"}
    return {"steps": STEPS, "seeds": list(SEEDS), "arms": arms, "comparisons": comparisons}


def main(argv: list[str] | None = None) -> int:
    """Run every ablation arm, print the table, and write the JSON results."""
    parser = argparse.ArgumentParser(description="Run the calibration ablations.")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("runs") / "ablations.json")
    args = parser.parse_args(argv)
    data = get_data()
    rows = [row for arm, recipe in ARMS.items() for row in run_arm(arm, recipe, data)]
    summary = summarize(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rows": rows, "summary": summary}, indent=2), encoding="utf-8")
    for arm, stats in summary["arms"].items():
        print(
            f"{arm:16} ECE {stats['mean_ece']:.4f} (SD {stats['sd_ece']:.4f})  "
            f"F1 effect {summary['comparisons'].get(arm, {}).get('macro_f1_change', 0.0):+.4f}  "
            f"T {stats['temperature_mean']:.3f}  ECE after T {stats['ece_after_temperature']:.4f}"
        )
    for arm, comparison in summary["comparisons"].items():
        print(
            f"{arm:16} ECE effect {comparison['ece_effect']:+.4f} "
            f"(95% CI {comparison['ece_ci_low']:+.4f} to {comparison['ece_ci_high']:+.4f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
