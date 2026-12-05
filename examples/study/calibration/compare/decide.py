"""Apply the prose plan's confirm rule to a results file."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from gepa.oa.study import paired_t_test

GUARD_NAME = "macro_f1"
GUARD_MAX_DROP = 0.01


def _pairs(rows: list[dict[str, Any]]) -> tuple[list[float], list[float], list[float]]:
    """Return paired baseline ECE, treatment ECE, and F1 changes at confirm."""
    confirm = [row for row in rows if row["role"] == "confirm"]
    by_key = {(row["arm"], row["seed"]): row for row in confirm}
    seeds = sorted({row["seed"] for row in confirm})
    base = [by_key[("ce", seed)]["metrics"]["ece"] for seed in seeds]
    treat = [by_key[("ce+brier", seed)]["metrics"]["ece"] for seed in seeds]
    f1 = [
        by_key[("ce+brier", seed)]["metrics"][GUARD_NAME] - by_key[("ce", seed)]["metrics"][GUARD_NAME]
        for seed in seeds
    ]
    return base, treat, f1


def decide(rows: list[dict[str, Any]], alpha: float) -> dict[str, Any]:
    """Apply the guard and the paired t rule, and return the verdict."""
    base, treat, f1 = _pairs(rows)
    estimate = paired_t_test(treat, base, confidence=1.0 - alpha)
    guard_change = statistics.fmean(f1)
    if guard_change < -GUARD_MAX_DROP:
        verdict = "KILLED"
        reason = f"macro F1 fell {abs(guard_change):.4f}, more than {GUARD_MAX_DROP}"
    elif estimate.ci_low > 0:
        verdict = "CONFIRMED"
        reason = "confirm lower bound excludes zero"
    elif estimate.ci_high < 0:
        verdict = "REFUTED"
        reason = "confirm upper bound is below zero"
    else:
        verdict = "INCONCLUSIVE"
        reason = "confirm interval includes zero"
    return {
        "verdict": verdict,
        "reason": reason,
        "seeds": estimate.n_units,
        "ece_effect": estimate.estimate,
        "ci_low": estimate.ci_low,
        "ci_high": estimate.ci_high,
        "alpha": alpha,
        "macro_f1_change": guard_change,
    }


def main(argv: list[str] | None = None) -> int:
    """Read a results file, print the decision, and optionally write it as JSON."""
    parser = argparse.ArgumentParser(description="Apply the prose plan's confirm rule.")
    parser.add_argument("--results", type=Path, default=Path("runs/prose/results.json"))
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    decision = decide(payload["rows"], args.alpha)
    if args.json is not None:
        args.json.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(
        f"{decision['verdict']}: ECE effect {decision['ece_effect']:+.4f} "
        f"({1 - decision['alpha']:.0%} CI {decision['ci_low']:+.4f} to {decision['ci_high']:+.4f}, "
        f"{decision['seeds']} seeds); macro F1 change {decision['macro_f1_change']:+.4f}; {decision['reason']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
