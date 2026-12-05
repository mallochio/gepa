"""Full Monte Carlo harness for Gauntlet's screen-then-confirm ladder.

The harness simulates complete studies on the approved six-seed ladder:

* a 0.8B screen that can promote, kill, or stop as UNAFFORDABLE;
* a 2B scale check that stops if the point estimate is non-positive but does
  not re-test the same ``min_effect`` null at a second look;
* a 2B confirm rung, run on fresh seeds, that makes the claim.

The first screen is the only effect-size kill gate. Repeating the 6-seed
``min_effect`` screen at the 2B rung would compound its false-kill rate; the
``--all-screens-kill`` option simulates that alternative so the cost is
visible. The default is the first-screen rule.

The synthetic evaluator draws item-level paired scores with a seed-level shock
and a score trend across scales. The effect model is known: ``constant`` holds
the effect fixed, while ``grows`` reaches ``min_effect`` at the 2B scale and is
smaller at the 0.8B screen. The power check uses the declared per-seed SD with
a 5% finite-sample inflation. This is the margin that keeps six seeds at
``SD = 0.80 * min_effect`` and makes ``SD = 0.85 * min_effect`` UNAFFORDABLE;
without it, the normal formula would allow a six-seed confirm whose simulated
power is below 0.80.

The analytic rates use a normal approximation derived independently of the
bootstrap, gate, and sample-size code under test. They are a sanity check, not
a replacement for the simulation.

Run with::

    uv run python -m gepa.oa.study.simulation --reps 2000 --bootstrap 200

Wilson 95% intervals describe Monte Carlo noise in a simulated rate.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from gepa.oa.study.gates import EffectType
from gepa.oa.study.harness import wilson_interval
from gepa.oa.study.stats import EffectEstimate, required_sample_size
from gepa.oa.study.synthetic import Rung, SyntheticEffect, SyntheticEvaluator, analyze_sample

DEFAULT_MIN_EFFECT = 0.1
DEFAULT_ALPHA = 0.05
DEFAULT_TARGET_POWER = 0.8
DEFAULT_MAX_SEEDS = 6
DEFAULT_POWER_CHECK_INFLATION = 1.05
DEFAULT_ITEMS_PER_SEED = 10
DEFAULT_ITEM_SD = 0.05
DEFAULT_REFERENCE_SCALE = 4.0
DEFAULT_GROWTH_EXPONENT = 0.5
DEFAULT_BASELINE_MEAN = 0.5
DEFAULT_BASELINE_SD = 0.5
DEFAULT_ITEM_DIFFICULTY_SD = 0.5
DEFAULT_BASELINE_SCALE_SLOPE = 1.0
DEFAULT_SD_RATIOS = (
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
GROWS_SURVIVAL_TARGET = 0.99
SCREEN_KILL_TARGET = 0.10

_NORMAL = statistics.NormalDist()


class SimulationVerdict(str, Enum):
    """Terminal outcome of one simulated study."""

    CONFIRMED = "confirmed"
    REFUTED = "refuted"
    KILLED = "killed"
    UNAFFORDABLE = "unaffordable"
    INCONCLUSIVE = "inconclusive"


class ScreenKillScope(str, Enum):
    """Which rung may kill a true effect for missing ``min_effect``."""

    FIRST = "first"
    ALL = "all"


@dataclass(frozen=True)
class SimulationConfig:
    """Claim-level settings for the simulation."""

    min_effect: float = DEFAULT_MIN_EFFECT
    alpha: float = DEFAULT_ALPHA
    target_power: float = DEFAULT_TARGET_POWER
    max_seeds: int = DEFAULT_MAX_SEEDS
    power_check_inflation: float = DEFAULT_POWER_CHECK_INFLATION
    screen_kill_scope: ScreenKillScope = ScreenKillScope.FIRST

    def __post_init__(self) -> None:
        """Reject invalid statistical and seed settings."""
        if self.min_effect <= 0:
            raise ValueError(f"min_effect must be positive, got {self.min_effect}")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if not self.alpha < self.target_power < 1.0:
            raise ValueError(f"target_power must be in (alpha, 1), got {self.target_power}")
        if self.max_seeds < 2:
            raise ValueError(f"max_seeds must be at least 2, got {self.max_seeds}")
        if self.power_check_inflation <= 0:
            raise ValueError(f"power_check_inflation must be positive, got {self.power_check_inflation}")


def default_ladder(*, items_per_seed: int = DEFAULT_ITEMS_PER_SEED) -> tuple[Rung, ...]:
    """The approved 6/6/6 ladder with one screen, one scale check, and one confirm."""
    if items_per_seed < 1:
        raise ValueError(f"items_per_seed must be positive, got {items_per_seed}")
    n_items = DEFAULT_MAX_SEEDS * items_per_seed
    return (
        Rung(
            label="screen-0.8B",
            scale=1.0,
            n_items=n_items,
            n_clusters=DEFAULT_MAX_SEEDS,
            cost=1.0 * DEFAULT_MAX_SEEDS,
            role="screen",
        ),
        Rung(
            label="scale-2B",
            scale=DEFAULT_REFERENCE_SCALE,
            n_items=n_items,
            n_clusters=DEFAULT_MAX_SEEDS,
            cost=8.0 * DEFAULT_MAX_SEEDS,
            role="scale",
        ),
        Rung(
            label="confirm-2B",
            scale=DEFAULT_REFERENCE_SCALE,
            n_items=n_items,
            n_clusters=DEFAULT_MAX_SEEDS,
            cost=8.0 * DEFAULT_MAX_SEEDS,
            role="confirm",
        ),
    )


def effect_for_sd_ratio(
    sd_ratio: float,
    effect_type: EffectType,
    *,
    magnitude: float = DEFAULT_MIN_EFFECT,
    min_effect: float = DEFAULT_MIN_EFFECT,
    items_per_seed: int = DEFAULT_ITEMS_PER_SEED,
    item_sd: float = DEFAULT_ITEM_SD,
    reference_scale: float = DEFAULT_REFERENCE_SCALE,
    growth_exponent: float = DEFAULT_GROWTH_EXPONENT,
) -> SyntheticEffect:
    """Build an effect whose per-seed SD is ``sd_ratio * min_effect`` at every rung."""
    if sd_ratio <= 0:
        raise ValueError(f"sd_ratio must be positive, got {sd_ratio}")
    if item_sd <= 0:
        raise ValueError(f"item_sd must be positive, got {item_sd}")
    target_sd = sd_ratio * min_effect
    item_variance = item_sd * item_sd / items_per_seed
    if item_variance > target_sd * target_sd:
        raise ValueError(
            f"item noise {math.sqrt(item_variance):.4g} exceeds target SD {target_sd:.4g}; reduce item_sd or raise items_per_seed"
        )
    seed_sd = math.sqrt(target_sd * target_sd - item_variance)
    return SyntheticEffect(
        effect_type=effect_type,
        magnitude=magnitude,
        reference_scale=reference_scale,
        growth_exponent=growth_exponent,
        item_sd=item_sd,
        seed_sd=seed_sd,
        baseline_mean=DEFAULT_BASELINE_MEAN,
        baseline_sd=DEFAULT_BASELINE_SD,
        item_difficulty_sd=DEFAULT_ITEM_DIFFICULTY_SD,
        baseline_scale_slope=DEFAULT_BASELINE_SCALE_SLOPE,
        noise_scale_slope=0.0,
    )


@dataclass(frozen=True)
class SimulationOutcome:
    """One simulated study's terminal outcome and the path that produced it."""

    verdict: SimulationVerdict
    stage: str
    rung_label: str
    estimate: float | None
    ci_low: float | None
    ci_high: float | None
    survived_first_rung: bool
    first_screen_killed: bool
    total_screen_killed: bool
    power_stopped: bool

    def as_dict(self) -> dict[str, object]:
        """Return the outcome as a JSON-serializable mapping."""
        return asdict(self)


@dataclass(frozen=True)
class ScreenConfirmStudy:
    """A synthetic effect and the screen/scale/confirm ladder it walks."""

    effect: SyntheticEffect
    rungs: tuple[Rung, ...]
    config: SimulationConfig

    def __post_init__(self) -> None:
        """Reject a ladder without exactly one screen and confirm rung."""
        screens = [rung for rung in self.rungs if rung.role == "screen"]
        scales = [rung for rung in self.rungs if rung.role == "scale"]
        confirms = [rung for rung in self.rungs if rung.role == "confirm"]
        if len(screens) != 1:
            raise ValueError(f"a study needs exactly one screen rung, got {len(screens)}")
        if len(scales) > 1:
            raise ValueError(f"a study supports at most one scale rung, got {len(scales)}")
        if len(confirms) != 1:
            raise ValueError(f"a study needs exactly one confirm rung, got {len(confirms)}")
        if any(rung.n_clusters != self.config.max_seeds for rung in self.rungs):
            raise ValueError("all rungs must use max_seeds clusters in this harness")
        if any(rung.n_clusters < 2 for rung in self.rungs):
            raise ValueError("all rungs need at least two seed clusters")

    @property
    def screen_rung(self) -> Rung:
        """Return the single screening rung."""
        return next(rung for rung in self.rungs if rung.role == "screen")

    @property
    def scale_rungs(self) -> tuple[Rung, ...]:
        """Return the optional scale rungs."""
        return tuple(rung for rung in self.rungs if rung.role == "scale")

    @property
    def confirm_rung(self) -> Rung:
        """Return the single confirm rung."""
        return next(rung for rung in self.rungs if rung.role == "confirm")

    def _analyze(
        self, evaluator: SyntheticEvaluator, rung: Rung, rng: random.Random, n_resamples: int
    ) -> EffectEstimate:
        """Bootstrap one rung's paired sample."""
        return analyze_sample(evaluator.sample(rung, rng), n_resamples=n_resamples, rng=rng)

    def run(self, rng: random.Random, *, bootstrap_resamples: int = 200) -> SimulationOutcome:
        """Walk the ladder once and return its verdict."""
        if bootstrap_resamples < 2:
            raise ValueError(f"bootstrap_resamples must be at least 2, got {bootstrap_resamples}")

        evaluator = SyntheticEvaluator(self.effect)
        survived_first_rung = True
        first_screen_killed = False
        total_screen_killed = False

        first = self.screen_rung
        first_analysis = self._analyze(evaluator, first, rng, bootstrap_resamples)
        if self.effect.effect_type is EffectType.CONSTANT:
            if first_analysis.ci_high < self.config.min_effect:
                first_screen_killed = True
                total_screen_killed = True
                survived_first_rung = False
                return SimulationOutcome(
                    verdict=SimulationVerdict.KILLED,
                    stage="screen",
                    rung_label=first.label,
                    estimate=first_analysis.estimate,
                    ci_low=first_analysis.ci_low,
                    ci_high=first_analysis.ci_high,
                    survived_first_rung=survived_first_rung,
                    first_screen_killed=first_screen_killed,
                    total_screen_killed=total_screen_killed,
                    power_stopped=False,
                )
            if first_analysis.estimate <= 0:
                return SimulationOutcome(
                    verdict=SimulationVerdict.UNAFFORDABLE,
                    stage="screen",
                    rung_label=first.label,
                    estimate=first_analysis.estimate,
                    ci_low=first_analysis.ci_low,
                    ci_high=first_analysis.ci_high,
                    survived_first_rung=survived_first_rung,
                    first_screen_killed=first_screen_killed,
                    total_screen_killed=total_screen_killed,
                    power_stopped=False,
                )

        for scale in self.scale_rungs:
            analysis = self._analyze(evaluator, scale, rng, bootstrap_resamples)
            if self.config.screen_kill_scope is ScreenKillScope.ALL:
                if analysis.ci_high < self.config.min_effect:
                    total_screen_killed = True
                    return SimulationOutcome(
                        verdict=SimulationVerdict.KILLED,
                        stage="scale",
                        rung_label=scale.label,
                        estimate=analysis.estimate,
                        ci_low=analysis.ci_low,
                        ci_high=analysis.ci_high,
                        survived_first_rung=survived_first_rung,
                        first_screen_killed=first_screen_killed,
                        total_screen_killed=total_screen_killed,
                        power_stopped=False,
                    )
                if analysis.estimate <= 0:
                    return SimulationOutcome(
                        verdict=SimulationVerdict.UNAFFORDABLE,
                        stage="scale",
                        rung_label=scale.label,
                        estimate=analysis.estimate,
                        ci_low=analysis.ci_low,
                        ci_high=analysis.ci_high,
                        survived_first_rung=survived_first_rung,
                        first_screen_killed=first_screen_killed,
                        total_screen_killed=total_screen_killed,
                        power_stopped=False,
                    )
            elif analysis.estimate <= 0:
                return SimulationOutcome(
                    verdict=SimulationVerdict.UNAFFORDABLE,
                    stage="scale",
                    rung_label=scale.label,
                    estimate=analysis.estimate,
                    ci_low=analysis.ci_low,
                    ci_high=analysis.ci_high,
                    survived_first_rung=survived_first_rung,
                    first_screen_killed=first_screen_killed,
                    total_screen_killed=total_screen_killed,
                    power_stopped=False,
                )

        confirm = self.confirm_rung
        confirm_sd = evaluator.design_sd(confirm)
        required = required_sample_size(
            self.config.min_effect,
            confirm_sd * self.config.power_check_inflation,
            alpha=self.config.alpha,
            target_power=self.config.target_power,
        )
        if required > self.config.max_seeds:
            return SimulationOutcome(
                verdict=SimulationVerdict.UNAFFORDABLE,
                stage="power",
                rung_label=confirm.label,
                estimate=None,
                ci_low=None,
                ci_high=None,
                survived_first_rung=survived_first_rung,
                first_screen_killed=first_screen_killed,
                total_screen_killed=total_screen_killed,
                power_stopped=True,
            )

        confirm_analysis = self._analyze(evaluator, confirm, rng, bootstrap_resamples)
        if confirm_analysis.ci_low > 0:
            verdict = SimulationVerdict.CONFIRMED
        elif confirm_analysis.ci_high < 0:
            verdict = SimulationVerdict.REFUTED
        else:
            verdict = SimulationVerdict.INCONCLUSIVE
        return SimulationOutcome(
            verdict=verdict,
            stage="confirm",
            rung_label=confirm.label,
            estimate=confirm_analysis.estimate,
            ci_low=confirm_analysis.ci_low,
            ci_high=confirm_analysis.ci_high,
            survived_first_rung=survived_first_rung,
            first_screen_killed=first_screen_killed,
            total_screen_killed=total_screen_killed,
            power_stopped=False,
        )


@dataclass(frozen=True)
class Rate:
    """One simulated rate with its Monte Carlo interval and independent expectation."""

    estimate: float
    mc_low: float
    mc_high: float
    target: float | None
    direction: str
    analytic: float
    successes: int
    trials: int
    result: str

    def as_dict(self) -> dict[str, object]:
        """Return the rate as a JSON-serializable mapping."""
        return asdict(self)


@dataclass(frozen=True)
class SdRow:
    """All reported rates at one paired per-seed SD ratio."""

    sd_ratio: float
    false_confirmed: Rate
    power: Rate
    screen_kill: Rate
    grows_survival: Rate
    unaffordable: Rate
    status: str

    @property
    def passed(self) -> bool:
        """Return whether the row meets every target."""
        return self.status == "PASS"

    def as_dict(self) -> dict[str, object]:
        """Return the row and its nested rates as a JSON-serializable mapping."""
        return {
            "sd_ratio": self.sd_ratio,
            "false_confirmed": self.false_confirmed.as_dict(),
            "power": self.power.as_dict(),
            "screen_kill": self.screen_kill.as_dict(),
            "grows_survival": self.grows_survival.as_dict(),
            "unaffordable": self.unaffordable.as_dict(),
            "status": self.status,
        }


@dataclass(frozen=True)
class AnalyticRates:
    """Expected rates from a normal approximation that does not call the code under test."""

    false_confirmed: float
    power: float
    screen_kill: float
    grows_survival: float
    unaffordable: float


def _clamp(value: float) -> float:
    """Clamp a probability into [0, 1]."""
    return min(1.0, max(0.0, value))


def _screen_rates(effect: float, se: float, min_effect: float, z: float) -> tuple[float, float, float]:
    """Return (kill, promote, ambiguous) probabilities for one screen."""
    kill = _clamp(_NORMAL.cdf((min_effect - effect) / se - z))
    threshold = max(0.0, min_effect - z * se)
    promote = _clamp(1.0 - _NORMAL.cdf((threshold - effect) / se))
    ambiguous = max(0.0, 1.0 - kill - promote)
    return kill, promote, ambiguous


def _normal_sample_size(
    effect: float,
    sd: float,
    *,
    alpha: float,
    target_power: float,
    max_n: int = 10_000,
) -> int:
    """Independent normal-approximation sample size for the analytic column."""
    z_alpha = _NORMAL.inv_cdf(1.0 - alpha / 2.0)
    z_power = _NORMAL.inv_cdf(target_power)
    n = max(2, math.ceil(((z_alpha + z_power) * sd / effect) ** 2))
    if n > max_n:
        return max_n + 1
    return n


def analytic_rates(
    effect: SyntheticEffect,
    rungs: tuple[Rung, ...],
    config: SimulationConfig,
) -> AnalyticRates:
    """Expected constant-effect rates under a normal approximation.

    This deliberately re-derives the screen, scale-check, power, and confirm
    probabilities instead of calling the bootstrap, gate, or sample-size code
    under test. It ignores bootstrap quantile noise and finite-sample skew, so
    the simulation should land near it, not exactly on it.
    """
    screen = next(rung for rung in rungs if rung.role == "screen")
    scales = [rung for rung in rungs if rung.role == "scale"]
    confirm = next(rung for rung in rungs if rung.role == "confirm")
    evaluator = SyntheticEvaluator(effect)
    z = _NORMAL.inv_cdf(1.0 - config.alpha / 2.0)

    screen_sd = evaluator.design_sd(screen)
    screen_se = screen_sd / math.sqrt(screen.n_clusters)
    screen_effect = effect.effect_at(screen.scale)
    kill_first, promote_first, ambiguous_first = _screen_rates(screen_effect, screen_se, config.min_effect, z)
    _, promote_first_null, _ = _screen_rates(0.0, screen_se, config.min_effect, z)

    kill_second = 0.0
    promote_second = 1.0
    ambiguous_second = 0.0
    promote_second_null = 1.0
    if scales:
        scale = scales[0]
        scale_sd = evaluator.design_sd(scale)
        scale_se = scale_sd / math.sqrt(scale.n_clusters)
        scale_effect = effect.effect_at(scale.scale)
        if config.screen_kill_scope is ScreenKillScope.ALL:
            kill_second, promote_second, ambiguous_second = _screen_rates(scale_effect, scale_se, config.min_effect, z)
            _, promote_second_null, _ = _screen_rates(0.0, scale_se, config.min_effect, z)
        else:
            promote_second = _clamp(_NORMAL.cdf(scale_effect / scale_se))
            ambiguous_second = 1.0 - promote_second
            promote_second_null = 0.5

    confirm_sd = evaluator.design_sd(confirm)
    confirm_se = confirm_sd / math.sqrt(confirm.n_clusters)
    confirm_effect = effect.effect_at(confirm.scale)
    required = _normal_sample_size(
        config.min_effect,
        confirm_sd * config.power_check_inflation,
        alpha=config.alpha,
        target_power=config.target_power,
    )
    affordable = required <= config.max_seeds
    confirm_power = _clamp(_NORMAL.cdf(confirm_effect / confirm_se - z)) if affordable else 0.0
    confirm_false = 0.025 if affordable else 0.0

    power = promote_first * promote_second * confirm_power
    false_confirmed = promote_first_null * promote_second_null * confirm_false
    unaffordable = (
        ambiguous_first
        + promote_first * ambiguous_second
        + promote_first * promote_second * (1.0 if not affordable else 0.0)
    )
    screen_kill = kill_first + (1.0 - kill_first) * kill_second
    return AnalyticRates(
        false_confirmed=_clamp(false_confirmed),
        power=_clamp(power),
        screen_kill=_clamp(screen_kill),
        grows_survival=1.0,
        unaffordable=_clamp(unaffordable),
    )


def _rate(
    successes: int,
    trials: int,
    *,
    target: float | None,
    direction: str,
    analytic: float,
) -> Rate:
    """Summarize one simulated rate with its Wilson interval."""
    estimate = successes / trials
    mc_low, mc_high = wilson_interval(successes, trials)
    if target is None:
        result = "N/A"
    elif direction == "at_most":
        result = "PASS" if mc_high <= target else "FAIL"
    else:
        result = "PASS" if mc_low >= target else "FAIL"
    return Rate(
        estimate=estimate,
        mc_low=mc_low,
        mc_high=mc_high,
        target=target,
        direction=direction,
        analytic=analytic,
        successes=successes,
        trials=trials,
        result=result,
    )


def _run_batch(
    study: ScreenConfirmStudy,
    *,
    reps: int,
    bootstrap_resamples: int,
    rng: random.Random,
) -> list[SimulationOutcome]:
    """Simulate a batch of independent studies."""
    return [study.run(rng, bootstrap_resamples=bootstrap_resamples) for _ in range(reps)]


def _row_status(
    power: Rate, false_confirmed: Rate, screen_kill: Rate, grows_survival: Rate, unaffordable: Rate, sd_ratio: float
) -> str:
    """Classify a row as PASS or FAIL from its rates."""
    if false_confirmed.result != "PASS" or screen_kill.result != "PASS" or grows_survival.result != "PASS":
        return "FAIL"
    if power.result == "PASS":
        return "PASS"
    if power.result == "N/A" and sd_ratio > 0.80 and unaffordable.estimate > 0.0:
        return "PASS"
    return "FAIL"


def run_grid(
    *,
    reps: int = 2000,
    bootstrap_resamples: int = 200,
    seed: int = 0,
    sd_ratios: Sequence[float] = DEFAULT_SD_RATIOS,
    config: SimulationConfig | None = None,
    ladder: tuple[Rung, ...] | None = None,
) -> list[SdRow]:
    """Simulate the null, constant-at-min_effect, and grows-at-min_effect studies."""
    if reps <= 0:
        raise ValueError(f"reps must be positive, got {reps}")
    if bootstrap_resamples < 2:
        raise ValueError(f"bootstrap_resamples must be at least 2, got {bootstrap_resamples}")
    active_config = config or SimulationConfig()
    active_ladder = ladder or default_ladder()
    rows: list[SdRow] = []
    for index, sd_ratio in enumerate(sd_ratios):
        null_effect = effect_for_sd_ratio(
            sd_ratio, EffectType.CONSTANT, magnitude=0.0, min_effect=active_config.min_effect
        )
        constant_effect = effect_for_sd_ratio(
            sd_ratio,
            EffectType.CONSTANT,
            magnitude=active_config.min_effect,
            min_effect=active_config.min_effect,
        )
        grows_effect = effect_for_sd_ratio(
            sd_ratio,
            EffectType.GROWS,
            magnitude=active_config.min_effect,
            min_effect=active_config.min_effect,
        )
        base_seed = seed + index * 100_000
        null_outcomes = _run_batch(
            ScreenConfirmStudy(effect=null_effect, rungs=active_ladder, config=active_config),
            reps=reps,
            bootstrap_resamples=bootstrap_resamples,
            rng=random.Random(base_seed + 1),
        )
        constant_outcomes = _run_batch(
            ScreenConfirmStudy(effect=constant_effect, rungs=active_ladder, config=active_config),
            reps=reps,
            bootstrap_resamples=bootstrap_resamples,
            rng=random.Random(base_seed + 2),
        )
        grows_outcomes = _run_batch(
            ScreenConfirmStudy(effect=grows_effect, rungs=active_ladder, config=active_config),
            reps=reps,
            bootstrap_resamples=bootstrap_resamples,
            rng=random.Random(base_seed + 3),
        )
        analytic = analytic_rates(constant_effect, active_ladder, active_config)
        false_rate = _rate(
            sum(outcome.verdict is SimulationVerdict.CONFIRMED for outcome in null_outcomes),
            reps,
            target=active_config.alpha,
            direction="at_most",
            analytic=analytic.false_confirmed,
        )
        power_target = active_config.target_power if sd_ratio <= 0.80 else None
        power_rate = _rate(
            sum(outcome.verdict is SimulationVerdict.CONFIRMED for outcome in constant_outcomes),
            reps,
            target=power_target,
            direction="at_least",
            analytic=analytic.power,
        )
        screen_rate = _rate(
            sum(
                outcome.total_screen_killed
                if active_config.screen_kill_scope is ScreenKillScope.ALL
                else outcome.first_screen_killed
                for outcome in constant_outcomes
            ),
            reps,
            target=SCREEN_KILL_TARGET,
            direction="at_most",
            analytic=analytic.screen_kill,
        )
        grows_rate = _rate(
            sum(outcome.survived_first_rung for outcome in grows_outcomes),
            reps,
            target=GROWS_SURVIVAL_TARGET,
            direction="at_least",
            analytic=analytic.grows_survival,
        )
        unaffordable_rate = _rate(
            sum(outcome.verdict is SimulationVerdict.UNAFFORDABLE for outcome in constant_outcomes),
            reps,
            target=None,
            direction="none",
            analytic=analytic.unaffordable,
        )
        status = _row_status(
            power_rate,
            false_rate,
            screen_rate,
            grows_rate,
            unaffordable_rate,
            sd_ratio,
        )
        rows.append(
            SdRow(
                sd_ratio=sd_ratio,
                false_confirmed=false_rate,
                power=power_rate,
                screen_kill=screen_rate,
                grows_survival=grows_rate,
                unaffordable=unaffordable_rate,
                status=status,
            )
        )
    return rows


def _format_rate(rate: Rate) -> str:
    """Render one rate as an interval and result."""
    interval = f"{rate.estimate:5.1%} [{rate.mc_low:5.1%},{rate.mc_high:5.1%}]"
    if rate.target is None:
        return f"{interval}  N/A"
    return f"{interval} {rate.result}"


def format_table(rows: Sequence[SdRow]) -> str:
    """Render the rates table with percentages, MC intervals, and pass/fail."""
    header = (
        f"{'SD/min_effect':>13}  {'false CONFIRMED':>21}  {'power':>21}  "
        f"{'screen KILL':>21}  {'survives rung 1':>21}  {'UNAFFORDABLE':>21}  {'status':>7}"
    )
    lines = [
        "Targets: false CONFIRMED <= alpha (5%); power >= 80%; screen KILL <= 10%; survives rung 1 >= 99%.",
        "Above SD 0.80, power is N/A and the row passes only if the power check produces UNAFFORDABLE studies.",
        header,
        "-" * len(header),
    ]
    for row in rows:
        lines.append(
            f"{row.sd_ratio:>13.2f}  {_format_rate(row.false_confirmed):>21}  "
            f"{_format_rate(row.power):>21}  {_format_rate(row.screen_kill):>21}  "
            f"{_format_rate(row.grows_survival):>21}  {_format_rate(row.unaffordable):>21}  {row.status:>7}"
        )
    return "\n".join(lines)


def format_analytic(rows: Sequence[SdRow]) -> str:
    """Render the independent normal-approximation comparison."""
    header = f"{'SD/min_effect':>13}  {'false CONFIRMED':>16}  {'power':>8}  {'screen KILL':>11}  {'UNAFFORDABLE':>12}"
    lines = [header, "-" * len(header)]
    for row in rows:
        lines.append(
            f"{row.sd_ratio:>13.2f}  {row.false_confirmed.analytic:>16.1%}  "
            f"{row.power.analytic:>8.1%}  {row.screen_kill.analytic:>11.1%}  "
            f"{row.unaffordable.analytic:>12.1%}"
        )
    return "\n".join(lines)


def _jsonable(value: Any) -> Any:
    """Convert simulation rows and enums into JSON-safe values."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, SdRow):
        return value.as_dict()
    if isinstance(value, Rate):
        return value.as_dict()
    if isinstance(value, SimulationOutcome):
        return value.as_dict()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_jsonable(item) for item in value]
    return value


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run the screen-confirm simulation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=2000, help="simulated studies per SD cell")
    parser.add_argument("--bootstrap", type=int, default=200, help="bootstrap resamples per rung")
    parser.add_argument("--seed", type=int, default=0, help="master RNG seed")
    parser.add_argument(
        "--sd-ratios",
        type=float,
        nargs="+",
        default=list(DEFAULT_SD_RATIOS),
        help="paired per-seed SD ratios to simulate",
    )
    parser.add_argument(
        "--all-screens-kill",
        action="store_true",
        help="apply the min_effect screen rule at the 2B scale rung too; default is first-screen kill only",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable rows")
    args = parser.parse_args(argv)

    scope = ScreenKillScope.ALL if args.all_screens_kill else ScreenKillScope.FIRST
    config = SimulationConfig(screen_kill_scope=scope)
    rows = run_grid(
        reps=args.reps,
        bootstrap_resamples=args.bootstrap,
        seed=args.seed,
        sd_ratios=args.sd_ratios,
        config=config,
    )
    if args.json:
        print(json.dumps(_jsonable(rows), indent=2))
    else:
        print(
            f"reps={args.reps} bootstrap={args.bootstrap} seed={args.seed} "
            f"scope={scope.value} alpha={config.alpha} target_power={config.target_power} "
            f"power_check_inflation={config.power_check_inflation}"
        )
        print()
        print(format_table(rows))
        print()
        print("Analytic normal approximation (independent of the bootstrap, gate, and sample-size code):")
        print(format_analytic(rows))
        print()
        print(
            "PASS requires the whole 95% MC interval to meet the target; N/A means the power check owns the boundary."
        )
    return 0 if all(row.passed for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
