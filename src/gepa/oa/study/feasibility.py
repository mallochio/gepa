"""Phase 1 feasibility grid for Gauntlet's seed-level gated ladder.

This is deliberately smaller than the general study harness. The question is
whether a ladder whose rungs use only 2-6 seeds per arm can meet three targets
across realistic paired per-seed noise:

* false CONFIRMED at most ``alpha`` when the true effect is zero;
* CONFIRMED at least ``target_power`` when the true effect equals ``min_effect``;
* first-rung ("screening") KILL of a true effect below 10%.

The model is a paired per-seed difference ``delta ~ Normal(effect, sigma)``.
At each rung the ladder draws ``n`` seeds, runs a paired percentile bootstrap,
and applies the same gates as the general harness with a frozen design SD.
A study runs rungs ``2, 3, ..., max_seeds``; ``max_seeds`` ranges over 2-6.
The simulation shares one trajectory per replicate across all ``max_seeds``
values: a study truncated at N sees exactly the rungs up to N, so its terminal
CONFIRMED/FAILED rung is the first terminal rung at or below N.

Run with::

    uv run python -m gepa.oa.study.feasibility --reps 2000 --bootstrap 250

The output is a JSON or text grid. Wilson 95% intervals describe Monte Carlo
noise in the simulated rate, not uncertainty about a real experiment.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from gepa.oa.study.gates import EffectType, GateAction, GateConfig, decide_gate
from gepa.oa.study.harness import wilson_interval
from gepa.oa.study.stats import paired_bootstrap

ALPHA = 0.05
TARGET_POWER = 0.80
SCREEN_KILL_MAX = 0.10
FUTILITY_FRACTION = 0.5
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


@dataclass(frozen=True)
class _Trajectory:
    confirmed_rung: int | None
    failed_rung: int | None
    first_rung_killed: bool


@dataclass(frozen=True)
class SeedCell:
    """One cell of the SD-ratio x max-seeds feasibility grid."""

    sd_ratio: float
    max_seeds: int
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
    any_kill: float
    any_kill_low: float
    any_kill_high: float
    status: str
    failing_checks: tuple[str, ...]
    borderline_checks: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _simulate_trajectory(
    *,
    sigma: float,
    true_effect: float,
    max_seeds: int,
    rng: random.Random,
    n_resamples: int,
) -> _Trajectory:
    config = GateConfig(
        min_effect=MIN_EFFECT,
        alpha=ALPHA,
        target_power=TARGET_POWER,
        futility_fraction=FUTILITY_FRACTION,
    )
    confirmed_rung: int | None = None
    failed_rung: int | None = None
    first_rung_killed = False

    for rung_index, n_seeds in enumerate(range(2, max_seeds + 1)):
        deltas = [rng.gauss(true_effect, sigma) for _ in range(n_seeds)]
        analysis = paired_bootstrap([0.0] * n_seeds, deltas, n_resamples=n_resamples, rng=rng)
        decision = decide_gate(
            analysis,
            scale=1.0,
            config=config,
            effect_type=EffectType.CONSTANT,
            reference_scale=1.0,
            growth_exponent=0.5,
            design_sd=sigma,
            has_next_rung=n_seeds < max_seeds,
            next_rung_affordable=n_seeds < max_seeds,
        )
        if rung_index == 0 and decision.action is GateAction.KILL:
            first_rung_killed = True
        if decision.action is GateAction.PROMOTE:
            confirmed_rung = n_seeds
            break
        if decision.action is GateAction.KILL:
            failed_rung = n_seeds
            break

    return _Trajectory(
        confirmed_rung=confirmed_rung,
        failed_rung=failed_rung,
        first_rung_killed=first_rung_killed,
    )


def _batch(
    *,
    sigma: float,
    true_effect: float,
    max_seeds: int,
    reps: int,
    n_resamples: int,
    rng: random.Random,
) -> list[_Trajectory]:
    return [
        _simulate_trajectory(
            sigma=sigma,
            true_effect=true_effect,
            max_seeds=max_seeds,
            rng=rng,
            n_resamples=n_resamples,
        )
        for _ in range(reps)
    ]


def _rate(successes: int, trials: int) -> tuple[float, float, float]:
    return successes / trials, *wilson_interval(successes, trials)


def _status(
    false_estimate: float,
    false_high: float,
    power_estimate: float,
    power_low: float,
    screen_estimate: float,
    screen_high: float,
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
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


def run_grid(
    *,
    reps: int = 2000,
    n_resamples: int = 250,
    seed: int = 0,
    sd_ratios: Sequence[float] = SD_RATIOS,
    seed_counts: Sequence[int] = SEED_COUNTS,
) -> list[SeedCell]:
    """Simulate the full SD-ratio x max-seeds grid."""
    if reps <= 0:
        raise ValueError(f"reps must be positive, got {reps}")
    if n_resamples < 2:
        raise ValueError(f"n_resamples must be at least 2, got {n_resamples}")
    max_seeds = max(seed_counts)
    cells: list[SeedCell] = []

    for index, sd_ratio in enumerate(sd_ratios):
        null_rng = random.Random(seed + index * 1000 + 1)
        effect_rng = random.Random(seed + index * 1000 + 2)
        null = _batch(
            sigma=sd_ratio,
            true_effect=0.0,
            max_seeds=max_seeds,
            reps=reps,
            n_resamples=n_resamples,
            rng=null_rng,
        )
        effect = _batch(
            sigma=sd_ratio,
            true_effect=MIN_EFFECT,
            max_seeds=max_seeds,
            reps=reps,
            n_resamples=n_resamples,
            rng=effect_rng,
        )

        for n_seeds in seed_counts:
            false_successes = sum(
                trajectory.confirmed_rung is not None and trajectory.confirmed_rung <= n_seeds for trajectory in null
            )
            power_successes = sum(
                trajectory.confirmed_rung is not None and trajectory.confirmed_rung <= n_seeds for trajectory in effect
            )
            screen_successes = sum(trajectory.first_rung_killed for trajectory in effect)
            any_kill_successes = sum(
                trajectory.failed_rung is not None and trajectory.failed_rung <= n_seeds for trajectory in effect
            )

            false_estimate, false_low, false_high = _rate(false_successes, reps)
            power_estimate, power_low, power_high = _rate(power_successes, reps)
            screen_estimate, screen_low, screen_high = _rate(screen_successes, reps)
            any_kill_estimate, any_kill_low, any_kill_high = _rate(any_kill_successes, reps)
            status, failing, borderline = _status(
                false_estimate,
                false_high,
                power_estimate,
                power_low,
                screen_estimate,
                screen_high,
            )
            cells.append(
                SeedCell(
                    sd_ratio=sd_ratio,
                    max_seeds=n_seeds,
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
                    any_kill=any_kill_estimate,
                    any_kill_low=any_kill_low,
                    any_kill_high=any_kill_high,
                    status=status,
                    failing_checks=failing,
                    borderline_checks=borderline,
                )
            )
    return cells


def _symbol(cell: SeedCell) -> str:
    if cell.status == "feasible":
        return "P"
    if cell.status == "borderline":
        return "~"
    return "X"


def format_grid(cells: Sequence[SeedCell], *, seed_counts: Sequence[int] = SEED_COUNTS) -> str:
    by_cell = {(cell.sd_ratio, cell.max_seeds): cell for cell in cells}
    sd_values = sorted({cell.sd_ratio for cell in cells})
    header = f"{'SD/min_effect':>13} " + " ".join(f"{n:>4}" for n in seed_counts)
    lines = [
        "Legend: P=feasible, ~=interval crosses a target, X=point estimate misses",
        header,
        "-" * len(header),
    ]
    for sd in sd_values:
        row = [f"{sd:>13.2f}"]
        for n in seed_counts:
            cell = by_cell[(sd, n)]
            row.append(f"{_symbol(cell):>4}")
        lines.append(" ".join(row))
    return "\n".join(lines)


def format_cells(cells: Sequence[SeedCell]) -> str:
    header = (
        f"{'SD':>5} {'seeds':>5} {'false CONFIRMED':>17} {'power':>17} "
        f"{'screen KILL':>17} {'any KILL':>17} {'status':>10} failures"
    )
    lines = [header, "-" * len(header)]
    for cell in cells:
        false_text = f"{cell.false_confirmed:5.1%} [{cell.false_low:4.1%},{cell.false_high:4.1%}]"
        power_text = f"{cell.power:5.1%} [{cell.power_low:4.1%},{cell.power_high:4.1%}]"
        screen_text = f"{cell.screen_kill:5.1%} [{cell.screen_low:4.1%},{cell.screen_high:4.1%}]"
        any_text = f"{cell.any_kill:5.1%} [{cell.any_kill_low:4.1%},{cell.any_kill_high:4.1%}]"
        failures = ",".join(cell.failing_checks) or "-"
        if cell.borderline_checks:
            failures += " / ~" + ",".join(cell.borderline_checks)
        lines.append(
            f"{cell.sd_ratio:>5.2f} {cell.max_seeds:>5} {false_text:>17} {power_text:>17} "
            f"{screen_text:>17} {any_text:>17} {cell.status:>10} {failures}"
        )
    return "\n".join(lines)


def summarize(cells: Sequence[SeedCell]) -> str:
    counts = {"feasible": 0, "borderline": 0, "fails": 0}
    for cell in cells:
        counts[cell.status] += 1
    feasible = [f"{cell.sd_ratio:.2f}x/{cell.max_seeds}s" for cell in cells if cell.status == "feasible"]
    return (
        f"{len(cells)} cells: {counts['feasible']} feasible, {counts['borderline']} borderline, "
        f"{counts['fails']} fail. Feasible: {', '.join(feasible) if feasible else 'none'}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=2000, help="simulated studies per SD ratio")
    parser.add_argument("--bootstrap", type=int, default=250, help="bootstrap resamples per rung")
    parser.add_argument("--seed", type=int, default=0, help="master RNG seed")
    parser.add_argument("--json", action="store_true", help="emit JSON cells")
    args = parser.parse_args(argv)

    cells = run_grid(reps=args.reps, n_resamples=args.bootstrap, seed=args.seed)
    if args.json:
        print(json.dumps([cell.as_dict() for cell in cells], indent=2))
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
        print(format_cells(cells))
    return 0 if any(cell.status == "feasible" for cell in cells) else 1


if __name__ == "__main__":
    sys.exit(main())
