"""Monte Carlo rates for the growing-effect trend rule.

The simulation walks the real gate with a ladder whose effect is declared to
grow with compute. It compares four truths on the same ladder: an effect that
grows, one that is flat, one that shrinks, and no effect at all. Every rung is
analyzed with the same paired t interval the runner uses, and the confirm rung
uses the runner's power check, paired t rule, and growth test. A growing claim
confirms only when both the effect and the slope exclude zero, so the confirm
test column can pass while the verdict does not.

Run with::

    uv run python -m gepa.oa.study.trend_simulation --reps 2000
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from gepa.oa.study.gates import Verdict
from gepa.oa.study.harness import wilson_interval
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.trend_truth import TrendConfig, TrendOutcome, TrendTruth, default_rungs, make_truth, simulate

DEFAULT_REPS = 2000
DEFAULT_SEEDS = 10
DEFAULT_SD_RATIOS = (0.25, 0.35, 0.40, 0.50, 0.80)
TREND_KILL_TARGET = 0.10


@dataclass(frozen=True)
class Rate:
    """One simulated rate with its Wilson interval and target."""

    name: str
    estimate: float
    mc_low: float
    mc_high: float
    target: float | None
    direction: str
    successes: int
    trials: int

    @property
    def result(self) -> str:
        """Return PASS, FAIL, or N/A for the rate's target."""
        if self.target is None:
            return "N/A"
        if self.direction == "at_most":
            return "PASS" if self.mc_high <= self.target else "FAIL"
        return "PASS" if self.mc_low >= self.target else "FAIL"


@dataclass(frozen=True)
class TruthRow:
    """All reported rates for one truth at one noise level."""

    truth: str
    sd_ratio: float
    confirmed: Rate
    reached: Rate
    confirm_only: Rate
    conditional: Rate
    trend_killed: Rate
    killed: Rate
    inconclusive: Rate
    unaffordable: Rate


def _rate(successes: int, trials: int, name: str, target: float | None, direction: str) -> Rate:
    """Summarize one rate with a Wilson interval."""
    estimate = successes / trials
    mc_low, mc_high = wilson_interval(successes, trials)
    return Rate(name, estimate, mc_low, mc_high, target, direction, successes, trials)


def _targets(truth: str, config: TrendConfig) -> tuple[tuple[float | None, str], tuple[float | None, str]]:
    """Return the target and direction for the verdict and for the confirm test alone."""
    if truth == "grows":
        return (config.target_power, "at_least"), (config.target_power, "at_least")
    if truth in {"flat", "null"}:
        confirm = (config.alpha / 2.0, "at_most") if truth == "null" else (None, "none")
        return (config.alpha, "at_most"), confirm
    return (None, "none"), (None, "none")


def run_row(
    truth: TrendTruth, rungs: Sequence[Rung], config: TrendConfig, *, ratio: float, reps: int, rng: random.Random
) -> TruthRow:
    """Simulate one truth and return its rates."""
    outcomes: list[TrendOutcome] = [simulate(truth, rungs, config, rng) for _ in range(reps)]
    confirmed = sum(outcome.confirmed for outcome in outcomes)
    reached = sum(outcome.reached_confirm for outcome in outcomes)
    confirm_only = sum(outcome.confirm_passed for outcome in outcomes)
    trend_killed = sum(outcome.trend_killed for outcome in outcomes)
    killed = sum(outcome.killed for outcome in outcomes)
    inconclusive = sum(outcome.verdict is Verdict.INCONCLUSIVE for outcome in outcomes)
    unaffordable = sum(outcome.unaffordable for outcome in outcomes)
    verdict_target, confirm_target = _targets(truth.name, config)
    return TruthRow(
        truth=truth.name,
        sd_ratio=ratio,
        confirmed=_rate(confirmed, reps, "CONFIRMED", *verdict_target),
        reached=_rate(reached, reps, "reached confirm", None, "none"),
        confirm_only=_rate(confirm_only, max(1, reached), "confirm test", *confirm_target),
        conditional=_rate(confirmed, max(1, reached), "both tests", *verdict_target),
        trend_killed=_rate(
            trend_killed, reps, "killed by trend", TREND_KILL_TARGET if truth.name == "grows" else None, "at_most"
        ),
        killed=_rate(killed, reps, "KILLED", None, "none"),
        inconclusive=_rate(inconclusive, reps, "INCONCLUSIVE", None, "none"),
        unaffordable=_rate(unaffordable, reps, "UNAFFORDABLE", None, "none"),
    )


def run_grid(
    *,
    reps: int = DEFAULT_REPS,
    seed: int = 0,
    seeds: int = DEFAULT_SEEDS,
    sd_ratios: Sequence[float] = DEFAULT_SD_RATIOS,
    config: TrendConfig | None = None,
) -> list[TruthRow]:
    """Simulate grows, flat, shrinks, and null truths at every SD ratio."""
    if reps <= 0:
        raise ValueError(f"reps must be positive, got {reps}")
    active = config or TrendConfig()
    rungs = default_rungs(seeds)
    rows: list[TruthRow] = []
    for index, ratio in enumerate(sd_ratios):
        for name_index, name in enumerate(("grows", "flat", "shrinks", "null")):
            truth = make_truth(name, ratio, active)
            rng = random.Random(seed + index * 10_000 + name_index)
            rows.append(run_row(truth, rungs, active, ratio=ratio, reps=reps, rng=rng))
    return rows


def _format(rate: Rate) -> str:
    """Render one rate and its interval."""
    return f"{rate.estimate:5.1%} [{rate.mc_low:5.1%},{rate.mc_high:5.1%}]"


def format_table(rows: Sequence[TruthRow]) -> str:
    """Render the truth table with Monte Carlo intervals."""
    header = (
        f"{'SD/effect':>9} {'truth':>8} {'CONFIRMED':>20} {'confirm test':>20} "
        f"{'both tests':>20} {'KILLED':>20} {'INCONCLUSIVE':>20} {'UNAFFORD':>20}"
    )
    lines = [
        "Targets: grows CONFIRMED >= 80%; flat and null CONFIRMED <= 5%; null confirm test <= 2.5%; grows trend KILL <= 10%.",
        header,
        "-" * len(header),
    ]
    for row in rows:
        lines.append(
            f"{row.sd_ratio:>9.2f} {row.truth:>8} {_format(row.confirmed):>20} {_format(row.confirm_only):>20} "
            f"{_format(row.conditional):>20} {_format(row.killed):>20} {_format(row.inconclusive):>20} "
            f"{_format(row.unaffordable):>20}"
        )
    return "\n".join(lines)


def _jsonable(value: Any) -> Any:
    """Convert rows and dataclasses into JSON-safe values."""
    if isinstance(value, TruthRow):
        return asdict(value)
    if isinstance(value, Rate):
        return asdict(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_jsonable(item) for item in value]
    return value


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and run the growing-effect simulation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS, help="simulated studies per truth and noise cell")
    parser.add_argument("--seed", type=int, default=0, help="master RNG seed")
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS, help="seed clusters per rung")
    parser.add_argument("--sd-ratios", type=float, nargs="+", default=list(DEFAULT_SD_RATIOS))
    parser.add_argument("--json", action="store_true", help="emit machine-readable rows")
    args = parser.parse_args(argv)
    rows = run_grid(reps=args.reps, seed=args.seed, seeds=args.seeds, sd_ratios=args.sd_ratios)
    if args.json:
        print(json.dumps(_jsonable(rows), indent=2))
    else:
        print(f"reps={args.reps} seed={args.seed} seeds={args.seeds} ladder=screen/scale/confirm at 1/2/4")
        print()
        print(format_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
