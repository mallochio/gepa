"""Monte Carlo rates for a constant-effect ladder, measured through the real runner.

Each row fixes the true per-seed SD as a multiple of ``smallest_effect`` and
runs three truths through :func:`gepa.oa.study.monte_carlo.run_many`:

* no effect on either split, which gives the false CONFIRMED rate;
* the effect on the development split only, the worst case for false
  CONFIRMED, because every screen passes and only the confirm test stands
  between the study and a wrong claim;
* a true effect of exactly ``smallest_effect`` on both splits, which gives
  power and the share of true effects each stop costs.

The declared ``expected_seed_sd`` equals the true SD unless
``--declared-sd-ratio`` fixes it, which shows what an optimistic noise prior
costs. A row whose plan the Study constructor rejects is listed with the
constructor's message instead of rates.

Run with::

    uv run python -m gepa.oa.study.simulation --reps 4000 --seeds 6

Wilson 95% intervals describe Monte Carlo noise in a simulated rate.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from gepa.oa.study.gates import EffectType, Verdict
from gepa.oa.study.monte_carlo import (
    NOISES,
    Rate,
    SimulatedRun,
    SimulatedSeeds,
    rate,
    run_many,
    seeded_rungs,
    simulated_study,
    verdict_rate,
)
from gepa.oa.study.spec import Claim, Ladder
from gepa.oa.study.synthetic import Rung, SyntheticEffect

DEFAULT_MIN_EFFECT = 0.1
DEFAULT_MAX_SEEDS = 6
DEFAULT_ITEMS_PER_SEED = 10
DEFAULT_ITEM_SD = 0.05
DEFAULT_REFERENCE_SCALE = 4.0
DEFAULT_GROWTH_EXPONENT = 0.5
DEFAULT_BASELINE_MEAN = 0.5
DEFAULT_BASELINE_SD = 0.5
DEFAULT_ITEM_DIFFICULTY_SD = 0.5
DEFAULT_BASELINE_SCALE_SLOPE = 1.0
DEFAULT_SD_RATIOS = (0.25, 0.35, 0.50, 0.65, 0.75, 0.80, 0.85, 1.00)


@dataclass(frozen=True)
class SimulationConfig:
    """The claim, seed count, and noise shape shared by every row."""

    smallest_effect: float = DEFAULT_MIN_EFFECT
    alpha: float = 0.05
    target_power: float = 0.8
    seeds: int = DEFAULT_MAX_SEEDS
    noise: str = "normal"
    skew_check: str = "block"
    declared_sd_ratio: float | None = None

    def claim(self, sd_ratio: float) -> Claim:
        """Return the claim a researcher would declare at this noise level."""
        declared = sd_ratio if self.declared_sd_ratio is None else self.declared_sd_ratio
        return Claim(
            smallest_effect=self.smallest_effect,
            alpha=self.alpha,
            target_power=self.target_power,
            expected_seed_sd=declared * self.smallest_effect,
            skew_check=self.skew_check,
        )


def default_ladder(*, items_per_seed: int = DEFAULT_ITEMS_PER_SEED) -> tuple[Rung, ...]:
    """The 6/6/6 ladder used by the item-level synthetic evaluator: one screen, one scale check, one confirm."""
    if items_per_seed < 1:
        raise ValueError(f"items_per_seed must be positive, got {items_per_seed}")
    examples = DEFAULT_MAX_SEEDS * items_per_seed
    return (
        Rung("screen-0.8B", 1.0, examples, DEFAULT_MAX_SEEDS, 1.0 * DEFAULT_MAX_SEEDS, "screen"),
        Rung("scale-2B", DEFAULT_REFERENCE_SCALE, examples, DEFAULT_MAX_SEEDS, 8.0 * DEFAULT_MAX_SEEDS, "scale"),
        Rung("confirm-2B", DEFAULT_REFERENCE_SCALE, examples, DEFAULT_MAX_SEEDS, 8.0 * DEFAULT_MAX_SEEDS, "confirm"),
    )


def effect_for_sd_ratio(
    sd_ratio: float,
    effect_type: EffectType,
    *,
    magnitude: float = DEFAULT_MIN_EFFECT,
    smallest_effect: float = DEFAULT_MIN_EFFECT,
    items_per_seed: int = DEFAULT_ITEMS_PER_SEED,
    item_sd: float = DEFAULT_ITEM_SD,
) -> SyntheticEffect:
    """Build an item-level effect whose per-seed SD is ``sd_ratio * smallest_effect`` at every rung."""
    if sd_ratio <= 0 or item_sd <= 0:
        raise ValueError(f"sd_ratio and item_sd must be positive, got {sd_ratio} and {item_sd}")
    target_variance = (sd_ratio * smallest_effect) ** 2
    item_variance = item_sd * item_sd / items_per_seed
    if item_variance > target_variance:
        raise ValueError("item noise exceeds the target per-seed SD; reduce item_sd or raise items_per_seed")
    return SyntheticEffect(
        effect_type=effect_type,
        magnitude=magnitude,
        reference_scale=DEFAULT_REFERENCE_SCALE,
        growth_exponent=DEFAULT_GROWTH_EXPONENT,
        item_sd=item_sd,
        seed_sd=math.sqrt(target_variance - item_variance),
        baseline_mean=DEFAULT_BASELINE_MEAN,
        baseline_sd=DEFAULT_BASELINE_SD,
        item_difficulty_sd=DEFAULT_ITEM_DIFFICULTY_SD,
        baseline_scale_slope=DEFAULT_BASELINE_SCALE_SLOPE,
    )


@dataclass(frozen=True)
class SdRow:
    """The rates at one true per-seed SD, each from the real runner."""

    sd_ratio: float
    false_confirmed: Rate
    false_confirmed_dev_only: Rate
    unpromising_null: Rate
    power: Rate
    screen_kill: Rate
    unaffordable: Rate
    inconclusive: Rate


@dataclass(frozen=True)
class Grid:
    """The simulated rows, and the SD ratios whose plan the Study constructor rejected."""

    rows: tuple[SdRow, ...]
    rejected: tuple[tuple[float, str], ...]


def _runs(
    config: SimulationConfig, sd_ratio: float, dev_effect: float, held_out_effect: float, reps: int, rng_seed: int
) -> list[SimulatedRun]:
    """Run one truth through the real runner."""
    rungs = seeded_rungs(config.seeds)
    effects = {rung.label: held_out_effect if rung.role == "confirm" else dev_effect for rung in rungs}
    evaluator = SimulatedSeeds(effects, sd_ratio * config.smallest_effect, noise=config.noise, rng_seed=rng_seed)
    return run_many(simulated_study(config.claim(sd_ratio), Ladder(rungs=rungs), evaluator), reps)


def run_row(sd_ratio: float, config: SimulationConfig, *, reps: int, seed: int = 0) -> SdRow:
    """Simulate the three truths at one SD ratio; raises ValueError when the constructor rejects the plan."""
    effect = config.smallest_effect
    null = _runs(config, sd_ratio, 0.0, 0.0, reps, seed + 1)
    dev_only = _runs(config, sd_ratio, effect, 0.0, reps, seed + 2)
    true = _runs(config, sd_ratio, effect, effect, reps, seed + 3)
    first_screen_kills = sum(run.verdict is Verdict.KILLED and run.stopped_at == "screen" for run in true)
    return SdRow(
        sd_ratio=sd_ratio,
        false_confirmed=verdict_rate(null, Verdict.CONFIRMED),
        false_confirmed_dev_only=verdict_rate(dev_only, Verdict.CONFIRMED),
        unpromising_null=verdict_rate(null, Verdict.UNPROMISING),
        power=verdict_rate(true, Verdict.CONFIRMED),
        screen_kill=rate(first_screen_kills, reps),
        unaffordable=verdict_rate(true, Verdict.UNAFFORDABLE),
        inconclusive=verdict_rate(true, Verdict.INCONCLUSIVE),
    )


def run_grid(
    *,
    reps: int = 2000,
    seed: int = 0,
    sd_ratios: Sequence[float] = DEFAULT_SD_RATIOS,
    config: SimulationConfig | None = None,
) -> Grid:
    """Simulate every SD ratio, collecting the plans the Study constructor rejects."""
    if reps <= 0:
        raise ValueError(f"reps must be positive, got {reps}")
    active = config or SimulationConfig()
    rows: list[SdRow] = []
    rejected: list[tuple[float, str]] = []
    for index, sd_ratio in enumerate(sd_ratios):
        try:
            rows.append(run_row(sd_ratio, active, reps=reps, seed=seed + index * 100_000))
        except ValueError as exc:
            rejected.append((sd_ratio, str(exc)))
    return Grid(tuple(rows), tuple(rejected))


def format_table(grid: Grid) -> str:
    """Render the rates table with Monte Carlo intervals."""
    columns = ("no effect: CONFIRMED", "dev-only effect: CONFIRMED", "no effect: UNPROMISING")
    columns += ("true effect: CONFIRMED", "first-screen KILLED", "UNAFFORDABLE", "INCONCLUSIVE")
    header = f"{'SD/effect':>9}  " + "  ".join(f"{column:>26}" for column in columns)
    lines = [header, "-" * len(header)]
    for row in grid.rows:
        rates = (row.false_confirmed, row.false_confirmed_dev_only, row.unpromising_null)
        rates += (row.power, row.screen_kill, row.unaffordable, row.inconclusive)
        lines.append(f"{row.sd_ratio:>9.2f}  " + "  ".join(f"{rate!s:>26}" for rate in rates))
    for sd_ratio, message in grid.rejected:
        lines.append(f"{sd_ratio:>9.2f}  rejected when the Study is built: {message}")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=2000, help="simulated studies per truth and SD row")
    parser.add_argument("--seed", type=int, default=0, help="master RNG seed")
    parser.add_argument("--seeds", type=int, default=DEFAULT_MAX_SEEDS, help="seeds at every rung")
    parser.add_argument("--sd-ratios", type=float, nargs="+", default=list(DEFAULT_SD_RATIOS))
    parser.add_argument(
        "--declared-sd-ratio", type=float, default=None, help="declared SD ratio; default: the true one"
    )
    parser.add_argument("--noise", choices=NOISES, default="normal", help="shape of the per-seed differences")
    parser.add_argument("--skew-check", choices=("block", "warn"), default="block", help="Claim.skew_check")
    parser.add_argument("--json", action="store_true", help="emit machine-readable rows")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and run the constant-effect simulation."""
    args = _parser().parse_args(argv)
    config = SimulationConfig(
        seeds=args.seeds, noise=args.noise, skew_check=args.skew_check, declared_sd_ratio=args.declared_sd_ratio
    )
    grid = run_grid(reps=args.reps, seed=args.seed, sd_ratios=args.sd_ratios, config=config)
    if args.json:
        print(json.dumps(asdict(grid), indent=2))
        return 0
    print(
        f"reps={args.reps} seed={args.seed} seeds={config.seeds} noise={config.noise} skew_check={config.skew_check} "
        f"alpha={config.alpha} target_power={config.target_power} ladder=screen/scale/confirm"
    )
    print()
    print(format_table(grid))
    return 0


if __name__ == "__main__":
    sys.exit(main())
