"""Phase 1 feasibility grid for Gauntlet's screen-then-confirm ladder.

This follows the gate rules in the Gauntlet design:

* A **screen** rung is not inferential. It promotes when the effect's upper
  confidence bound is at least ``min_effect`` and the point estimate is above
  zero. It kills when the upper bound is below ``min_effect``. A screen that
  promotes releases the confirm rung's budget; it does not make the claim.
* A **confirm** rung runs the claim's test on fresh seeds. It confirms when the
  lower confidence bound is above zero. The power check must be satisfied
  before the confirm rung is affordable: if the required number of seeds
  exceeds the rung's seed cap, the study is UNAFFORDABLE.
* Only the confirm rung can return CONFIRMED, so screening looks do not
  accumulate false positives.

The simulation is a paired per-seed difference ``delta ~ Normal(effect,
sigma)``. Each cell uses the same seed count for the screen and the confirm
rung, so the grid is a diagonal through the 2-6 seed space. The approved
default is screen=6, confirm=6; the earlier design default screen=4, confirm=6
point is reported separately for comparison. A study starts at the screen
rung; only screens that promote reach the confirm rung. Screen and confirm
samples are independent, which models fresh confirmation seeds.

Run with::

    uv run python -m gepa.oa.study.feasibility --reps 2000 --bootstrap 250

Wilson 95% intervals describe Monte Carlo noise in the simulated rate, not
uncertainty about a real experiment.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from gepa.oa.study.harness import wilson_interval
from gepa.oa.study.stats import paired_bootstrap, required_sample_size

ALPHA = 0.05
TARGET_POWER = 0.80
SCREEN_KILL_MAX = 0.10
MIN_EFFECT = 1.0

SD_RATIOS = (
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    1.00,
    1.25,
    1.50,
    2.00,
)
SEED_COUNTS = (2, 3, 4, 5, 6)
DEFAULT_SCREEN_SEEDS = 6
DEFAULT_CONFIRM_SEEDS = 6


@dataclass(frozen=True)
class SeedCell:
    """One cell of the SD-ratio x seed-count feasibility grid."""

    sd_ratio: float
    screen_seeds: int
    confirm_seeds: int
    reps: int
    false_confirmed: float
    false_low: float
    false_high: float
    power: float
    power_low: float
    power_high: float
    screen_kill: float
    screen_low: float
    screen_high: float
    unaffordable: float
    unaffordable_low: float
    unaffordable_high: float
    status: str
    failing_checks: tuple[str, ...]
    borderline_checks: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        """Return the cell as a JSON-serializable mapping."""
        return asdict(self)


def _screen_decision(sigma: float, screen_seeds: int, true_effect: float, rng: random.Random, n_resamples: int) -> str:
    """Return the screen outcome for one simulated study.

    The upper bound can reach ``min_effect`` with a negative point estimate
    only with a very wide interval. The screen cannot promote it.
    """
    deltas = [rng.gauss(true_effect, sigma) for _ in range(screen_seeds)]
    analysis = paired_bootstrap([0.0] * screen_seeds, deltas, n_resamples=n_resamples, rng=rng)
    if analysis.ci_high < MIN_EFFECT:
        return "killed"
    if analysis.estimate <= 0.0:
        return "unaffordable"
    return "promoted"


def _confirm_decision(
    sigma: float,
    confirm_seeds: int,
    true_effect: float,
    rng: random.Random,
    n_resamples: int,
) -> str:
    """Return the confirm outcome for one simulated study."""
    deltas = [rng.gauss(true_effect, sigma) for _ in range(confirm_seeds)]
    analysis = paired_bootstrap([0.0] * confirm_seeds, deltas, n_resamples=n_resamples, rng=rng)
    if analysis.ci_low > 0.0:
        return "confirmed"
    if analysis.ci_high < 0.0:
        return "refuted"
    return "inconclusive"


def _trial(
    *,
    sigma: float,
    screen_seeds: int,
    confirm_seeds: int,
    true_effect: float,
    rng: random.Random,
    n_resamples: int,
) -> str:
    """Run the screen and, when it promotes, the confirm rung."""
    screen = _screen_decision(sigma, screen_seeds, true_effect, rng, n_resamples)
    if screen != "promoted":
        return screen

    required = required_sample_size(MIN_EFFECT, sigma, alpha=ALPHA, target_power=TARGET_POWER)
    if required > confirm_seeds:
        return "unaffordable"
    return _confirm_decision(sigma, confirm_seeds, true_effect, rng, n_resamples)


def _batch(
    *,
    sigma: float,
    screen_seeds: int,
    confirm_seeds: int,
    true_effect: float,
    reps: int,
    n_resamples: int,
    rng: random.Random,
) -> list[str]:
    """Run a batch of independent trials."""
    return [
        _trial(
            sigma=sigma,
            screen_seeds=screen_seeds,
            confirm_seeds=confirm_seeds,
            true_effect=true_effect,
            rng=rng,
            n_resamples=n_resamples,
        )
        for _ in range(reps)
    ]


def _rate(successes: int, trials: int) -> tuple[float, float, float]:
    """Return a rate and its Wilson interval."""
    return successes / trials, *wilson_interval(successes, trials)


def _status(
    false_estimate: float,
    false_high: float,
    power_estimate: float,
    power_low: float,
    screen_estimate: float,
    screen_high: float,
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """Classify a cell and name its failing and borderline checks."""
    checks = {
        "alpha": false_estimate <= ALPHA,
        "power": power_estimate >= TARGET_POWER,
        "screen_kill": screen_estimate <= SCREEN_KILL_MAX,
    }
    interval_checks = {
        "alpha": false_high <= ALPHA,
        "power": power_low >= TARGET_POWER,
        "screen_kill": screen_high <= SCREEN_KILL_MAX,
    }
    failing = tuple(name for name, passed in checks.items() if not passed)
    borderline = tuple(name for name, passed in interval_checks.items() if not passed and checks[name])
    if failing:
        return "fails", failing, borderline
    if borderline:
        return "borderline", failing, borderline
    return "feasible", failing, borderline


def _cell(
    *,
    sd_ratio: float,
    screen_seeds: int,
    confirm_seeds: int,
    reps: int,
    n_resamples: int,
    seed: int,
) -> SeedCell:
    """Simulate the null and effect scenarios for one grid cell."""
    null_rng = random.Random(seed + 1)
    effect_rng = random.Random(seed + 2)
    null = _batch(
        sigma=sd_ratio,
        screen_seeds=screen_seeds,
        confirm_seeds=confirm_seeds,
        true_effect=0.0,
        reps=reps,
        n_resamples=n_resamples,
        rng=null_rng,
    )
    effect = _batch(
        sigma=sd_ratio,
        screen_seeds=screen_seeds,
        confirm_seeds=confirm_seeds,
        true_effect=MIN_EFFECT,
        reps=reps,
        n_resamples=n_resamples,
        rng=effect_rng,
    )

    false_successes = sum(outcome == "confirmed" for outcome in null)
    power_successes = sum(outcome == "confirmed" for outcome in effect)
    screen_successes = sum(outcome == "killed" for outcome in effect)
    unaffordable_successes = sum(outcome == "unaffordable" for outcome in effect)

    false_estimate, false_low, false_high = _rate(false_successes, reps)
    power_estimate, power_low, power_high = _rate(power_successes, reps)
    screen_estimate, screen_low, screen_high = _rate(screen_successes, reps)
    unaffordable_estimate, unaffordable_low, unaffordable_high = _rate(unaffordable_successes, reps)
    status, failing, borderline = _status(
        false_estimate,
        false_high,
        power_estimate,
        power_low,
        screen_estimate,
        screen_high,
    )
    return SeedCell(
        sd_ratio=sd_ratio,
        screen_seeds=screen_seeds,
        confirm_seeds=confirm_seeds,
        reps=reps,
        false_confirmed=false_estimate,
        false_low=false_low,
        false_high=false_high,
        power=power_estimate,
        power_low=power_low,
        power_high=power_high,
        screen_kill=screen_estimate,
        screen_low=screen_low,
        screen_high=screen_high,
        unaffordable=unaffordable_estimate,
        unaffordable_low=unaffordable_low,
        unaffordable_high=unaffordable_high,
        status=status,
        failing_checks=failing,
        borderline_checks=borderline,
    )


def run_grid(
    *,
    reps: int = 2000,
    n_resamples: int = 250,
    seed: int = 0,
    sd_ratios: Sequence[float] = SD_RATIOS,
    seed_counts: Sequence[int] = SEED_COUNTS,
) -> list[SeedCell]:
    """Simulate the diagonal screen=confirm=N grid."""
    if reps <= 0:
        raise ValueError(f"reps must be positive, got {reps}")
    if n_resamples < 2:
        raise ValueError(f"n_resamples must be at least 2, got {n_resamples}")
    cells: list[SeedCell] = []
    for sd_index, sd_ratio in enumerate(sd_ratios):
        for seed_index, n_seeds in enumerate(seed_counts):
            cells.append(
                _cell(
                    sd_ratio=sd_ratio,
                    screen_seeds=n_seeds,
                    confirm_seeds=n_seeds,
                    reps=reps,
                    n_resamples=n_resamples,
                    seed=seed + sd_index * 1000 + seed_index * 10,
                )
            )
    return cells


def run_reference_grid(
    *,
    screen_seeds: int,
    confirm_seeds: int,
    reps: int = 2000,
    n_resamples: int = 250,
    seed: int = 0,
    sd_ratios: Sequence[float] = SD_RATIOS,
) -> list[SeedCell]:
    """Simulate the design's fixed screen/confirm seed counts across SD."""
    cells: list[SeedCell] = []
    for sd_index, sd_ratio in enumerate(sd_ratios):
        cells.append(
            _cell(
                sd_ratio=sd_ratio,
                screen_seeds=screen_seeds,
                confirm_seeds=confirm_seeds,
                reps=reps,
                n_resamples=n_resamples,
                seed=seed + sd_index * 1000 + 500,
            )
        )
    return cells


def _symbol(cell: SeedCell) -> str:
    """Return the one-character status symbol for a cell."""
    if cell.status == "feasible":
        return "P"
    if cell.status == "borderline":
        return "~"
    return "X"


def format_grid(cells: Sequence[SeedCell], *, seed_counts: Sequence[int] = SEED_COUNTS) -> str:
    """Render the SD-ratio by seed-count feasibility grid."""
    by_cell = {(cell.sd_ratio, cell.confirm_seeds): cell for cell in cells}
    sd_values = sorted({cell.sd_ratio for cell in cells})
    header = f"{'SD/min_effect':>13} " + " ".join(f"{n:>4}" for n in seed_counts)
    lines = [
        "Legend: P=feasible, ~=interval crosses a target, X=point estimate misses",
        "Columns are the seed count used for both the screen and the confirm rung.",
        header,
        "-" * len(header),
    ]
    for sd in sd_values:
        row = [f"{sd:>13.2f}"]
        for n in seed_counts:
            row.append(f"{_symbol(by_cell[(sd, n)]):>4}")
        lines.append(" ".join(row))
    return "\n".join(lines)


def format_cells(cells: Sequence[SeedCell]) -> str:
    """Render detailed rows for one or more cells."""
    header = (
        f"{'SD':>5} {'screen':>6} {'confirm':>7} {'false CONFIRMED':>17} {'power':>17} "
        f"{'screen KILL':>17} {'unaffordable':>17} {'status':>10} failures"
    )
    lines = [header, "-" * len(header)]
    for cell in cells:
        false_text = f"{cell.false_confirmed:5.1%} [{cell.false_low:4.1%},{cell.false_high:4.1%}]"
        power_text = f"{cell.power:5.1%} [{cell.power_low:4.1%},{cell.power_high:4.1%}]"
        screen_text = f"{cell.screen_kill:5.1%} [{cell.screen_low:4.1%},{cell.screen_high:4.1%}]"
        unaff_text = f"{cell.unaffordable:5.1%} [{cell.unaffordable_low:4.1%},{cell.unaffordable_high:4.1%}]"
        failures = ",".join(cell.failing_checks) or "-"
        if cell.borderline_checks:
            failures += " / ~" + ",".join(cell.borderline_checks)
        lines.append(
            f"{cell.sd_ratio:>5.2f} {cell.screen_seeds:>6} {cell.confirm_seeds:>7} "
            f"{false_text:>17} {power_text:>17} {screen_text:>17} {unaff_text:>17} "
            f"{cell.status:>10} {failures}"
        )
    return "\n".join(lines)


def summarize(cells: Sequence[SeedCell]) -> str:
    """Summarize how many cells pass, are borderline, or fail."""
    counts = {"feasible": 0, "borderline": 0, "fails": 0}
    for cell in cells:
        counts[cell.status] += 1
    feasible = [f"{cell.sd_ratio:.2f}x/{cell.confirm_seeds}s" for cell in cells if cell.status == "feasible"]
    return (
        f"{len(cells)} cells: {counts['feasible']} feasible, {counts['borderline']} borderline, "
        f"{counts['fails']} fail. Feasible: {', '.join(feasible) if feasible else 'none'}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run the feasibility grid."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=2000, help="simulated studies per cell")
    parser.add_argument("--bootstrap", type=int, default=250, help="bootstrap resamples per rung")
    parser.add_argument("--seed", type=int, default=0, help="master RNG seed")
    parser.add_argument("--json", action="store_true", help="emit JSON cells")
    args = parser.parse_args(argv)

    cells = run_grid(reps=args.reps, n_resamples=args.bootstrap, seed=args.seed)
    reference = run_reference_grid(
        screen_seeds=DEFAULT_SCREEN_SEEDS,
        confirm_seeds=DEFAULT_CONFIRM_SEEDS,
        reps=args.reps,
        n_resamples=args.bootstrap,
        seed=args.seed + 900_000,
    )
    if args.json:
        print(
            json.dumps(
                {"diagonal": [cell.as_dict() for cell in cells], "reference": [cell.as_dict() for cell in reference]}
            )
        )
    else:
        print(
            f"reps={args.reps} bootstrap={args.bootstrap} alpha={ALPHA} "
            f"target_power={TARGET_POWER} screen_kill_max={SCREEN_KILL_MAX}"
        )
        print()
        print(format_grid(cells))
        print()
        print(summarize(cells))
        print()
        print(f"Reference: approved default screen={DEFAULT_SCREEN_SEEDS}, confirm={DEFAULT_CONFIRM_SEEDS}")
        print(format_cells(reference))
    return 0 if any(cell.status == "feasible" for cell in cells) else 1


if __name__ == "__main__":
    sys.exit(main())
