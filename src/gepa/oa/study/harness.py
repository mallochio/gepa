"""Monte Carlo calibration harness for the gated study ladder.

Run it with::

    uv run python -m gepa.oa.study.harness --reps 2000 --bootstrap 500

The harness simulates three ground truths through the same gate stack:

1. a null claim (true effect 0),
2. a constant effect exactly at ``smallest_effect``,
3. a grows effect that reaches ``smallest_effect`` at the final rung.

From those runs it estimates four rates, each with a Wilson 95% Monte Carlo
interval:

* false CONFIRMED under the null should be at most ``alpha``;
* CONFIRMED at ``smallest_effect`` should be at least the target power;
* screening should kill a true effect less than 10% of the time;
* grows-type effects should survive the first rung (target 90%; the design
  brief fixes the 10% false-kill budget but not a separate survival number).

``analytic_rates`` derives the same quantities from the normal approximation
without importing the gate or statistics code under test. It is a sanity check
on the simulation, not a replacement for it: the simulation exercises the
bootstrap, the finite-cluster design, and the sequential gates. The 15-cluster
screen has heavier bootstrap tails than the normal approximation, so the
screening-kill and grows-survival rates sit above/below their analytic values;
the simulation is authoritative for those two.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

from gepa.oa.study.gates import EffectType, GateConfig, Verdict
from gepa.oa.study.synthetic import Rung, SyntheticEffect
from gepa.oa.study.synthetic_study import SimulatedStudy, StudyOutcome

DEFAULT_MIN_EFFECT = 0.1
DEFAULT_ALPHA = 0.05
DEFAULT_TARGET_POWER = 0.8
DEFAULT_FUTILITY_FRACTION = 0.5
DEFAULT_REFERENCE_SCALE = 16.0
DEFAULT_GROWTH_EXPONENT = 0.5
DEFAULT_ITEM_SD = 0.5
DEFAULT_SEED_SD = 0.2
GROWS_SURVIVAL_TARGET = 0.90
SCREENING_KILL_TARGET = 0.10

DEFAULT_RUNGS = (
    Rung(label="screen", scale=1.0, examples=75, seeds=15, cost=1.0),
    Rung(label="middle", scale=4.0, examples=175, seeds=35, cost=4.0),
    Rung(label="full", scale=16.0, examples=400, seeds=80, cost=16.0),
)

_NORMAL = statistics.NormalDist()


@dataclass(frozen=True)
class StudySet:
    """The three ground truths the calibration run needs."""

    null: SimulatedStudy
    constant_at_smallest_effect: SimulatedStudy
    grows_at_smallest_effect: SimulatedStudy


@dataclass(frozen=True)
class RateSpec:
    """One reported rate and the simulation that estimates it."""

    study_key: str
    name: str
    direction: str
    target: float
    predicate: Callable[[StudyOutcome], bool]
    analytic_key: str


@dataclass(frozen=True)
class RateResult:
    """A simulated rate with its Monte Carlo interval and independent expectation."""

    name: str
    estimate: float
    mc_low: float
    mc_high: float
    target: float
    direction: str
    analytic: float
    successes: int
    trials: int

    @property
    def passed(self) -> bool:
        """Whether the point estimate meets the target."""
        return self.estimate <= self.target if self.direction == "at_most" else self.estimate >= self.target

    @property
    def mc_passed(self) -> bool:
        """Whether the whole Monte Carlo interval meets the target."""
        return self.mc_high <= self.target if self.direction == "at_most" else self.mc_low >= self.target

    @property
    def result_label(self) -> str:
        """Return ``PASS``, ``PASS*``, or ``FAIL`` for the rate."""
        if self.mc_passed:
            return "PASS"
        if self.passed:
            return "PASS*"
        return "FAIL"


def default_study_set(
    *,
    rungs: tuple[Rung, ...] = DEFAULT_RUNGS,
    smallest_effect: float = DEFAULT_MIN_EFFECT,
    alpha: float = DEFAULT_ALPHA,
    target_power: float = DEFAULT_TARGET_POWER,
    futility_fraction: float = DEFAULT_FUTILITY_FRACTION,
    reference_scale: float = DEFAULT_REFERENCE_SCALE,
    growth_exponent: float = DEFAULT_GROWTH_EXPONENT,
    item_sd: float = DEFAULT_ITEM_SD,
    seed_sd: float = DEFAULT_SEED_SD,
) -> StudySet:
    """Build the null, constant, and grows scenarios used for calibration."""
    config = GateConfig(
        smallest_effect=smallest_effect,
        alpha=alpha,
        target_power=target_power,
        futility_fraction=futility_fraction,
    )
    common = {
        "reference_scale": reference_scale,
        "growth_exponent": growth_exponent,
        "item_sd": item_sd,
        "seed_sd": seed_sd,
    }
    null_effect = SyntheticEffect(effect_type=EffectType.CONSTANT, magnitude=0.0, **common)
    constant_effect = SyntheticEffect(effect_type=EffectType.CONSTANT, magnitude=smallest_effect, **common)
    grows_effect = SyntheticEffect(effect_type=EffectType.GROWS, magnitude=smallest_effect, **common)
    return StudySet(
        null=SimulatedStudy(effect=null_effect, rungs=rungs, config=config),
        constant_at_smallest_effect=SimulatedStudy(effect=constant_effect, rungs=rungs, config=config),
        grows_at_smallest_effect=SimulatedStudy(effect=grows_effect, rungs=rungs, config=config),
    )


def default_rate_specs(studies: StudySet) -> tuple[RateSpec, ...]:
    """The four calibration rates and their targets."""
    return (
        RateSpec(
            study_key="null",
            name="false CONFIRMED (true effect = 0)",
            direction="at_most",
            target=studies.null.config.alpha,
            predicate=lambda outcome: outcome.verdict is Verdict.CONFIRMED,
            analytic_key="confirmed",
        ),
        RateSpec(
            study_key="constant",
            name="CONFIRMED (true effect = smallest_effect)",
            direction="at_least",
            target=studies.constant_at_smallest_effect.config.target_power,
            predicate=lambda outcome: outcome.verdict is Verdict.CONFIRMED,
            analytic_key="confirmed",
        ),
        RateSpec(
            study_key="constant",
            name="screening KILLED (true effect = smallest_effect)",
            direction="at_most",
            target=SCREENING_KILL_TARGET,
            predicate=lambda outcome: outcome.verdict is Verdict.FAILED,
            analytic_key="killed",
        ),
        RateSpec(
            study_key="grows",
            name="survived first rung (grows, effect = smallest_effect)",
            direction="at_least",
            target=GROWS_SURVIVAL_TARGET,
            predicate=lambda outcome: outcome.survived_first_rung,
            analytic_key="survived_first_rung",
        ),
    )


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if trials <= 0:
        raise ValueError(f"trials must be positive, got {trials}")
    if not 0 <= successes <= trials:
        raise ValueError(f"successes must be in [0, {trials}], got {successes}")
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    center = (proportion + z * z / (2.0 * trials)) / denominator
    half_width = z * math.sqrt(proportion * (1.0 - proportion) / trials + z * z / (4.0 * trials * trials)) / denominator
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _true_effect_at(effect: SyntheticEffect, scale: float) -> float:
    """Return the model's true effect at a compute scale."""
    if effect.effect_type is EffectType.CONSTANT:
        return effect.magnitude
    return effect.magnitude * (scale / effect.reference_scale) ** effect.growth_exponent


def _claim_effect_at(study: SimulatedStudy, scale: float) -> float:
    """Return the effect the claim expects at a compute scale."""
    effect = study.effect
    if effect.effect_type is EffectType.CONSTANT:
        return study.config.smallest_effect
    return study.config.smallest_effect * (scale / effect.reference_scale) ** effect.growth_exponent


def _design_sd(effect: SyntheticEffect, rung: Rung) -> float:
    """Return the cluster-mean standard deviation for a rung."""
    cluster_size = rung.examples // rung.seeds
    return math.sqrt(effect.seed_sd**2 + (effect.item_sd * rung.scale**effect.noise_scale_slope) ** 2 / cluster_size)


def _n_units(rung: Rung) -> int:
    """Return the number of independent resampling units in a rung."""
    return rung.seeds if rung.seeds < rung.examples else rung.examples


def _analytic_power(effect: float, sd: float, n: int, alpha: float) -> float:
    """Return two-sided z-test power under the normal approximation."""
    z_stat = abs(effect) * math.sqrt(n) / sd
    critical = _NORMAL.inv_cdf(1.0 - alpha / 2.0)
    return _NORMAL.cdf(z_stat - critical) + _NORMAL.cdf(-z_stat - critical)


def analytic_rates(study: SimulatedStudy) -> dict[str, float]:
    """Expected terminal rates under a normal approximation.

    This deliberately re-derives every formula instead of calling the gate or
    statistics modules. It ignores bootstrap quantile noise and finite-sample
    skew, so the simulation should land near it, not exactly on it.
    """
    z = _NORMAL.inv_cdf(1.0 - study.config.alpha / 2.0)
    active = 1.0
    confirmed = 0.0
    killed = 0.0
    survived_first_rung = 1.0
    spent = 0.0

    for index, rung in enumerate(study.rungs):
        true_effect = _true_effect_at(study.effect, rung.scale)
        expected = _claim_effect_at(study, rung.scale)
        design_sd = _design_sd(study.effect, rung)
        n_units = _n_units(rung)
        standard_error = design_sd / math.sqrt(n_units)

        p_kill = _NORMAL.cdf((study.config.futility_fraction * expected - true_effect) / standard_error - z)
        p_signal = _NORMAL.cdf(true_effect / standard_error - z)
        gate_power = _analytic_power(expected, design_sd, n_units, study.config.alpha)
        p_promote = p_signal if gate_power >= study.config.target_power else 0.0

        p_kill = min(max(p_kill, 0.0), 1.0)
        p_promote = min(max(p_promote, 0.0), max(0.0, 1.0 - p_kill))
        if index == 0:
            survived_first_rung = 1.0 - p_kill

        confirmed += active * p_promote
        killed += active * p_kill

        spent += rung.cost
        has_next_rung = index + 1 < len(study.rungs)
        if has_next_rung and study.budget is not None:
            next_rung_affordable = spent + study.rungs[index + 1].cost <= study.budget + 1e-12
        else:
            next_rung_affordable = has_next_rung
        if not (has_next_rung and next_rung_affordable):
            break
        active *= max(0.0, 1.0 - p_kill - p_promote)

    return {
        "confirmed": confirmed,
        "killed": killed,
        "inconclusive": max(0.0, 1.0 - confirmed - killed),
        "survived_first_rung": survived_first_rung,
    }


def _run_batch(
    study: SimulatedStudy,
    *,
    reps: int,
    bootstrap_resamples: int,
    rng: random.Random,
    label: str,
    verbose: bool,
) -> list[StudyOutcome]:
    """Simulate one scenario and report progress when asked."""
    if reps <= 0:
        raise ValueError(f"reps must be positive, got {reps}")
    progress_every = max(1, reps // 10)
    outcomes: list[StudyOutcome] = []
    for index in range(reps):
        outcomes.append(study.run(rng, bootstrap_resamples=bootstrap_resamples))
        if verbose and (index + 1) % progress_every == 0:
            print(f"  {label}: {index + 1}/{reps}", file=sys.stderr)
    return outcomes


def _rate_result(spec: RateSpec, outcomes: Sequence[StudyOutcome], analytic: float) -> RateResult:
    """Summarize one rate with its Wilson interval and analytic expectation."""
    successes = sum(1 for outcome in outcomes if spec.predicate(outcome))
    trials = len(outcomes)
    estimate = successes / trials
    mc_low, mc_high = wilson_interval(successes, trials)
    return RateResult(
        name=spec.name,
        estimate=estimate,
        mc_low=mc_low,
        mc_high=mc_high,
        target=spec.target,
        direction=spec.direction,
        analytic=analytic,
        successes=successes,
        trials=trials,
    )


def run_all(
    *,
    reps: int = 2000,
    bootstrap_resamples: int = 500,
    seed: int = 0,
    studies: StudySet | None = None,
    verbose: bool = False,
) -> list[RateResult]:
    """Run the three scenarios and return the four calibration rates."""
    if bootstrap_resamples < 2:
        raise ValueError(f"bootstrap_resamples must be at least 2, got {bootstrap_resamples}")
    study_set = default_study_set() if studies is None else studies
    specs = default_rate_specs(study_set)

    batches = {
        "null": _run_batch(
            study_set.null,
            reps=reps,
            bootstrap_resamples=bootstrap_resamples,
            rng=random.Random(seed + 1),
            label="null",
            verbose=verbose,
        ),
        "constant": _run_batch(
            study_set.constant_at_smallest_effect,
            reps=reps,
            bootstrap_resamples=bootstrap_resamples,
            rng=random.Random(seed + 2),
            label="constant",
            verbose=verbose,
        ),
        "grows": _run_batch(
            study_set.grows_at_smallest_effect,
            reps=reps,
            bootstrap_resamples=bootstrap_resamples,
            rng=random.Random(seed + 3),
            label="grows",
            verbose=verbose,
        ),
    }
    analytic = {
        "null": analytic_rates(study_set.null),
        "constant": analytic_rates(study_set.constant_at_smallest_effect),
        "grows": analytic_rates(study_set.grows_at_smallest_effect),
    }
    return [_rate_result(spec, batches[spec.study_key], analytic[spec.study_key][spec.analytic_key]) for spec in specs]


def format_setup(
    *,
    reps: int,
    bootstrap_resamples: int,
    seed: int,
    studies: StudySet,
) -> str:
    """Render the run configuration as a short header."""
    config = studies.null.config
    lines = [
        f"reps={reps}  bootstrap_resamples={bootstrap_resamples}  seed={seed}",
        (
            f"alpha={config.alpha}  target_power={config.target_power}  "
            f"smallest_effect={config.smallest_effect}  futility_fraction={config.futility_fraction}"
        ),
        "rungs: "
        + ", ".join(f"{r.label}(scale={r.scale:g}, n={r.examples}, clusters={r.seeds})" for r in studies.null.rungs),
    ]
    return "\n".join(lines)


def format_table(results: Sequence[RateResult]) -> str:
    """Render the rates table with percentages and Monte Carlo intervals."""
    header = (
        f"{'rate':<48} {'n/N':>12} {'estimate':>9} {'95% MC interval':>20} {'target':>12} {'analytic':>9} {'result':>7}"
    )
    lines = [header, "-" * len(header)]
    for result in results:
        comparator = "<=" if result.direction == "at_most" else ">="
        interval = f"[{result.mc_low:.2%}, {result.mc_high:.2%}]"
        target = f"{comparator} {result.target:.2%}"
        counts = f"{result.successes}/{result.trials}"
        lines.append(
            f"{result.name:<48} {counts:>12} "
            f"{result.estimate:>9.2%} {interval:>20} {target:>12} "
            f"{result.analytic:>9.2%} {result.result_label:>7}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run the calibration harness."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=2000, help="simulated studies per scenario")
    parser.add_argument("--bootstrap", type=int, default=500, help="bootstrap resamples per rung")
    parser.add_argument("--seed", type=int, default=0, help="master RNG seed")
    parser.add_argument("--json", action="store_true", help="emit machine-readable results")
    parser.add_argument("--quiet", action="store_true", help="suppress progress output")
    args = parser.parse_args(argv)

    studies = default_study_set()
    results = run_all(
        reps=args.reps,
        bootstrap_resamples=args.bootstrap,
        seed=args.seed,
        studies=studies,
        verbose=not args.quiet,
    )
    if args.json:
        print(json.dumps([asdict(result) for result in results], indent=2))
    else:
        print(format_setup(reps=args.reps, bootstrap_resamples=args.bootstrap, seed=args.seed, studies=studies))
        print()
        print(format_table(results))
        print()
        print("PASS = the whole 95% MC interval meets the target; PASS* = only the point estimate does.")
        print("analytic = normal approximation; the 15-cluster screen has heavier bootstrap tails.")
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
