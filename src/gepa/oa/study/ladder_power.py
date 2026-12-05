"""Whole-ladder power from a small, deterministic simulation.

The normal approximation used by the confirm test's sample-size formula is
optimistic at small seed counts and ignores the screen and scale gates. This
module walks the same gate, paired t interval, confirm power check, and growth
test the runner uses, with a fixed seed, so `study.check()` can report the
power a person would actually get from a ladder.

The simulation draws seed-level paired differences from the declared effect
curve and the declared per-seed SD. Like the runner, it stops a study as
unaffordable before a rung when the power check at the larger of the declared
SD and the previous rung's measured SD (times the safety margin) needs more
seeds than the rung's cap. Like the runner, it fits the growth slope on the
development rungs only. The runner's skew check withholds CONFIRMED from about
2.5% of studies with normal differences; the estimate subtracts that share
instead of simulating it. It does not call the evaluator or the ledger; a test
holds it to the real runner's rate. Three hundred studies is
enough to place the power within a few points and keeps the check fast.
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass
from functools import lru_cache

from gepa.oa.study.estimates import EffectEstimate
from gepa.oa.study.gates import EffectType, GateAction, GateConfig, decide_gate, expected_effect
from gepa.oa.study.skew import FALSE_FLAG_RATE, MIN_PAIRS
from gepa.oa.study.stats import required_sample_size
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.tdist import t_quantile
from gepa.oa.study.trend import TrendPoint, fit_trend

DEFAULT_TRIALS = 300
REQUIRED_MARGIN = 0.02


@dataclass(frozen=True)
class PowerPlan:
    """The declared effect, noise, and ladder used to estimate power."""

    rungs: tuple[Rung, ...]
    effect_over_compute: str
    growth_exponent: float
    smallest_effect: float
    alpha: float
    target_power: float
    expected_seed_sd: float
    sd_safety_margin: float
    skew_check: str = "block"

    @property
    def effect_type(self) -> EffectType:
        """Return the declared effect type."""
        return EffectType(self.effect_over_compute)

    @property
    def reference_scale(self) -> float:
        """Return the confirm rung's scale."""
        return self.rungs[-1].scale

    def effect_at(self, scale: float) -> float:
        """Return the declared effect at a compute scale."""
        return expected_effect(
            self.effect_type, self.smallest_effect, scale, self.reference_scale, self.growth_exponent
        )


@dataclass(frozen=True)
class LadderPower:
    """The simulated confirm rate of one ladder."""

    power: float
    trials: int


@lru_cache(maxsize=256)
def _critical(seeds: int, alpha: float) -> float:
    """Return the two-sided t critical value for one seed count."""
    return t_quantile(1.0 - alpha / 2.0, seeds - 1)


def _analysis(values: list[float], alpha: float) -> EffectEstimate:
    """Return the paired t interval for one rung's seed means."""
    count = len(values)
    estimate = statistics.fmean(values)
    unit_sd = statistics.stdev(values) if count > 1 else 0.0
    standard_error = unit_sd / math.sqrt(count)
    critical = _critical(count, alpha)
    return EffectEstimate(
        estimate, estimate - critical * standard_error, estimate + critical * standard_error, count, unit_sd
    )


def _config(plan: PowerPlan, rung: Rung, cap: int) -> GateConfig:
    """Return the gate settings for one simulated rung."""
    return GateConfig(
        smallest_effect=plan.smallest_effect,
        alpha=plan.alpha,
        target_power=plan.target_power,
        sd_safety_margin=plan.sd_safety_margin,
        max_seeds=cap,
        effect_type=plan.effect_type,
        reference_scale=plan.reference_scale,
        growth_exponent=plan.growth_exponent,
    )


def _power_stopped(plan: PowerPlan, measured_sd: float | None, cap: int) -> bool:
    """Return whether the runner's pre-rung power check stops the study as unaffordable."""
    sd = plan.expected_seed_sd
    if measured_sd is not None and measured_sd > 0:
        sd = max(sd, measured_sd * plan.sd_safety_margin)
    needed = required_sample_size(plan.smallest_effect, sd, alpha=plan.alpha, target_power=plan.target_power)
    return needed > cap


def _confirmed(plan: PowerPlan, analysis: EffectEstimate, trend: list[TrendPoint]) -> bool:
    """Apply the confirm rung's declared-SD power check and the declared confirm tests."""
    planning_sd = plan.expected_seed_sd * plan.sd_safety_margin
    needed = required_sample_size(plan.smallest_effect, planning_sd, alpha=plan.alpha, target_power=plan.target_power)
    if needed > analysis.n_units or analysis.ci_low <= 0.0:
        return False
    if plan.effect_type is EffectType.CONSTANT:
        return True
    fit = fit_trend(trend, confidence=1.0 - plan.alpha)
    return fit is not None and fit.ci_low > 0.0


def _kept_after_skew_check(plan: PowerPlan, seeds: int | None) -> float:
    """Return the share of confirmations the runner's skew check keeps when the differences are normal."""
    pairs = sum(rung.seeds if seeds is None else seeds for rung in plan.rungs)
    return 1.0 - FALSE_FLAG_RATE if plan.skew_check == "block" and pairs >= MIN_PAIRS else 1.0


def _screen(
    plan: PowerPlan,
    rung: Rung,
    index: int,
    values: list[float],
    cap: int,
    trend: list[TrendPoint],
    rng: random.Random,
) -> tuple[EffectEstimate, GateAction]:
    """Gate one screen or scale rung, extending up to its cap."""
    effect = plan.effect_at(rung.scale)
    while True:
        analysis = _analysis(values, plan.alpha)
        decision = decide_gate(
            analysis,
            scale=rung.scale,
            config=_config(plan, rung, cap),
            design_sd=plan.expected_seed_sd,
            has_next_rung=index + 1 < len(plan.rungs),
            next_rung_affordable=True,
            first_screen=index == 0,
            trend=tuple(trend),
        )
        if decision.action is not GateAction.EXTEND or len(values) >= cap:
            return analysis, decision.action
        target = min(cap, max(len(values) + 1, decision.required_seeds))
        values.extend(effect + rng.gauss(0.0, plan.expected_seed_sd) for _ in range(target - len(values)))


def _one_study(plan: PowerPlan, seeds: int | None, caps: list[int], rng: random.Random) -> bool:
    """Run one simulated study and return whether it confirms."""
    trend: list[TrendPoint] = []
    measured_sd: float | None = None
    for index, rung in enumerate(plan.rungs):
        if _power_stopped(plan, measured_sd, caps[index]):
            return False
        count = rung.seeds if seeds is None else seeds
        effect = plan.effect_at(rung.scale)
        values = [effect + rng.gauss(0.0, plan.expected_seed_sd) for _ in range(count)]
        if rung.role == "confirm":
            return _confirmed(plan, _analysis(values, plan.alpha), trend)
        analysis, action = _screen(plan, rung, index, values, caps[index], trend, rng)
        if action in {GateAction.KILL, GateAction.UNAFFORDABLE, GateAction.UNPROMISING}:
            return False
        trend.append(TrendPoint(rung.scale, analysis))
        measured_sd = analysis.unit_sd
    return False


def ladder_power(
    plan: PowerPlan, *, seeds: int | None = None, trials: int = DEFAULT_TRIALS, rng_seed: int = 0
) -> LadderPower:
    """Simulate one ladder with a fixed seed and return its confirmed rate."""
    if trials <= 0:
        raise ValueError(f"trials must be positive, got {trials}")
    if seeds is not None and seeds < 2:
        raise ValueError(f"seeds must be at least 2, got {seeds}")
    caps = [rung.cap if seeds is None else seeds for rung in plan.rungs]
    rng = random.Random(rng_seed)
    count = sum(_one_study(plan, seeds, caps, rng) for _ in range(trials))
    return LadderPower(_kept_after_skew_check(plan, seeds) * count / trials, trials)


def required_seeds(plan: PowerPlan, *, trials: int = DEFAULT_TRIALS, max_seeds: int = 64, start: int = 2) -> int | None:
    """Return the smallest uniform seed count reaching the target power."""
    for seeds in range(max(2, start), max_seeds + 1):
        result = ladder_power(plan, seeds=seeds, trials=trials, rng_seed=seed_for(plan, seeds))
        if result.power >= plan.target_power + REQUIRED_MARGIN:
            return seeds
    return None


def seed_for(plan: PowerPlan, seeds: int) -> int:
    """Return a deterministic RNG seed for one ladder size."""
    scales = sum(int(rung.scale * 1000) for rung in plan.rungs)
    return seeds * 1_000_003 + scales + int(plan.smallest_effect * 1_000_000)
