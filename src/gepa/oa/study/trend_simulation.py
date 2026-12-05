"""Monte Carlo rates for a growing-effect claim, measured through the real runner.

A growing claim is CONFIRMED only when the confirm test excludes zero on the
held-out split and the growth slope, fitted on the development-split rungs,
excludes zero too. The simulation compares four truths on one ladder: an effect
that grows as declared, one that is flat, one that shrinks, and no effect.

The default ladder has development rungs at compute scales 1, 2, and 4 and a
confirm rung at scale 4. The last scale rung sits at the confirm rung's scale so
the slope sees the ladder's full range without using the held-out split.
``--held-out-shift`` adds a constant to the true effect on the held-out split
only, to show that a split difference cannot pass as growth.

Run with::

    uv run python -m gepa.oa.study.trend_simulation --reps 2000
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from gepa.oa.study.gates import Verdict
from gepa.oa.study.monte_carlo import Rate, SimulatedSeeds, rate, run_many, seeded_rungs, simulated_study, verdict_rate
from gepa.oa.study.spec import Claim, Ladder
from gepa.oa.study.synthetic import Rung

DEFAULT_REPS = 2000
DEFAULT_SEEDS = 10
DEFAULT_SD_RATIOS = (0.25, 0.35, 0.40, 0.50, 0.80)
DEFAULT_DEV_SCALES = (1.0, 2.0, 4.0)
TRUTHS = ("grows", "flat", "shrinks", "null")


@dataclass(frozen=True)
class TrendConfig:
    """The growing claim, the ladder's scales, and the held-out shift shared by every truth."""

    smallest_effect: float = 0.1
    alpha: float = 0.05
    target_power: float = 0.8
    growth_exponent: float = 0.5
    seeds: int = DEFAULT_SEEDS
    dev_scales: tuple[float, ...] = DEFAULT_DEV_SCALES
    confirm_scale: float | None = None
    held_out_shift: float = 0.0

    def rungs(self) -> tuple[Rung, ...]:
        """Return the development rungs and the confirm rung."""
        confirm = self.dev_scales[-1] if self.confirm_scale is None else self.confirm_scale
        return seeded_rungs(self.seeds, self.dev_scales, confirm)

    def true_effect(self, truth: str, rung: Rung) -> float:
        """Return a truth's effect at one rung, shifted on the held-out split."""
        exponents = {"grows": self.growth_exponent, "flat": 0.0, "shrinks": -self.growth_exponent, "null": 0.0}
        magnitude = 0.0 if truth == "null" else self.smallest_effect
        reference = self.rungs()[-1].scale
        shift = self.held_out_shift if rung.role == "confirm" else 0.0
        return magnitude * (rung.scale / reference) ** exponents[truth] + shift


@dataclass(frozen=True)
class TruthRow:
    """The rates for one truth at one noise level, each from the real runner."""

    truth: str
    sd_ratio: float
    confirmed: Rate
    reached: Rate
    confirm_only: Rate
    killed: Rate
    inconclusive: Rate
    unaffordable: Rate
    unpromising: Rate


def run_row(truth: str, config: TrendConfig, *, ratio: float, reps: int, rng_seed: int = 0) -> TruthRow:
    """Simulate one truth at one SD ratio and return its rates."""
    rungs = config.rungs()
    sd = ratio * config.smallest_effect
    effects = {rung.label: config.true_effect(truth, rung) for rung in rungs}
    claim = Claim(
        smallest_effect=config.smallest_effect,
        alpha=config.alpha,
        target_power=config.target_power,
        expected_seed_sd=sd,
    )
    ladder = Ladder(rungs=rungs, effect_over_compute="grows", growth_exponent=config.growth_exponent)
    runs = run_many(simulated_study(claim, ladder, SimulatedSeeds(effects, sd, rng_seed=rng_seed)), reps)
    reached = sum(run.reached_confirm for run in runs)
    return TruthRow(
        truth=truth,
        sd_ratio=ratio,
        confirmed=verdict_rate(runs, Verdict.CONFIRMED),
        reached=rate(reached, reps),
        confirm_only=rate(sum(run.confirm_test_passed for run in runs), max(1, reached)),
        killed=verdict_rate(runs, Verdict.KILLED),
        inconclusive=verdict_rate(runs, Verdict.INCONCLUSIVE),
        unaffordable=verdict_rate(runs, Verdict.UNAFFORDABLE),
        unpromising=verdict_rate(runs, Verdict.UNPROMISING),
    )


def run_grid(
    *,
    reps: int = DEFAULT_REPS,
    seed: int = 0,
    sd_ratios: Sequence[float] = DEFAULT_SD_RATIOS,
    truths: Sequence[str] = TRUTHS,
    config: TrendConfig | None = None,
) -> list[TruthRow]:
    """Simulate every truth at every SD ratio."""
    if reps <= 0:
        raise ValueError(f"reps must be positive, got {reps}")
    active = config or TrendConfig()
    rows: list[TruthRow] = []
    for index, ratio in enumerate(sd_ratios):
        for truth_index, truth in enumerate(truths):
            rows.append(run_row(truth, active, ratio=ratio, reps=reps, rng_seed=seed + index * 10_000 + truth_index))
    return rows


def format_table(rows: Sequence[TruthRow]) -> str:
    """Render the truth table with Monte Carlo intervals."""
    columns = ("CONFIRMED", "reached confirm", "confirm test passed", "KILLED", "INCONCLUSIVE", "UNAFFORDABLE")
    header = f"{'SD/effect':>9} {'truth':>8} " + " ".join(f"{column:>20}" for column in (*columns, "UNPROMISING"))
    lines = [
        "A growing effect should be CONFIRMED at least 80% of the time; flat and null at most 2.5%.",
        "'confirm test passed' is a share of the studies that reached the confirm rung.",
        header,
        "-" * len(header),
    ]
    for row in rows:
        rates = (row.confirmed, row.reached, row.confirm_only, row.killed, row.inconclusive, row.unaffordable)
        cells = " ".join(f"{value!s:>20}" for value in (*rates, row.unpromising))
        lines.append(f"{row.sd_ratio:>9.2f} {row.truth:>8} {cells}")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS, help="simulated studies per truth and noise cell")
    parser.add_argument("--seed", type=int, default=0, help="master RNG seed")
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS, help="seeds at every rung")
    parser.add_argument("--sd-ratios", type=float, nargs="+", default=list(DEFAULT_SD_RATIOS))
    parser.add_argument("--truths", nargs="+", choices=TRUTHS, default=list(TRUTHS))
    parser.add_argument("--dev-scales", type=float, nargs="+", default=list(DEFAULT_DEV_SCALES))
    parser.add_argument("--confirm-scale", type=float, default=None, help="default: the last development scale")
    parser.add_argument("--held-out-shift", type=float, default=0.0, help="added to the held-out effect only")
    parser.add_argument("--json", action="store_true", help="emit machine-readable rows")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and run the growing-effect simulation."""
    args = _parser().parse_args(argv)
    config = TrendConfig(
        seeds=args.seeds,
        dev_scales=tuple(args.dev_scales),
        confirm_scale=args.confirm_scale,
        held_out_shift=args.held_out_shift,
    )
    rows = run_grid(reps=args.reps, seed=args.seed, sd_ratios=args.sd_ratios, truths=args.truths, config=config)
    if args.json:
        print(json.dumps([asdict(row) for row in rows], indent=2))
        return 0
    scales = "/".join(f"{rung.scale:g}" for rung in config.rungs())
    print(
        f"reps={args.reps} seed={args.seed} seeds={args.seeds} scales={scales} held_out_shift={args.held_out_shift:g}"
    )
    print()
    print(format_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
