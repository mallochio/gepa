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

When the claim covers seeds and items, the confirm test is the runner's
seed-and-item interval. The simulation draws the held-out item sample's shift
of the mean and its measured item variance from the declared ``item_sd`` and
the number of held-out items, and assumes seed and item variation simply add,
which is the cautious case. The development sample is drawn once per study and
shifts every screen and scale rung together, as it does in a real run. Like
the runner, the first screen's kill then uses an upper bound that counts the
development items too.
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass, replace
from functools import lru_cache

from gepa.oa.study.estimates import EffectEstimate, sample_sd
from gepa.oa.study.gates import EffectType, GateAction, GateConfig, decide_gate, expected_effect
from gepa.oa.study.item_interval import interval_from_terms
from gepa.oa.study.skew import FALSE_FLAG_RATE, MIN_PAIRS
from gepa.oa.study.stats import fits, seeds_for_power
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
    item_sd: float | None = None
    items: int | None = None

    def items_at(self, rung: Rung) -> int:
        """Return the evaluation items a rung scores: its examples, unless the plan overrides every rung."""
        return rung.examples if self.items is None else self.items

    @property
    def held_out_items(self) -> int:
        """Return the evaluation items the confirm rung scores."""
        return self.items_at(self.rungs[-1])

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


@dataclass(frozen=True)
class _ItemSample:
    """How one simulated item sample differs from the population: its shift of the mean and its measured variance."""

    luck: float = 0.0
    spread: float = 1.0


def _item_sample(items: int, rng: random.Random) -> _ItemSample:
    """Draw one item sample's standardized shift and the ratio of its measured variance to the true one."""
    return _ItemSample(rng.gauss(0.0, 1.0), rng.gammavariate((items - 1) / 2.0, 2.0) / (items - 1))


@dataclass(frozen=True)
class _Draws:
    """One simulated study's random source and its development and held-out item samples."""

    rng: random.Random
    dev: _ItemSample
    held_out: _ItemSample

    def sample(self, rung: Rung) -> _ItemSample:
        """Return the item sample a rung scores."""
        return self.held_out if rung.role == "confirm" else self.dev

    def seed_values(self, plan: PowerPlan, rung: Rung, count: int) -> list[float]:
        """Draw seed-level differences at one rung, shifted by its item sample when the claim counts items."""
        effect = plan.effect_at(rung.scale)
        if plan.item_sd is not None:
            effect += self.sample(rung).luck * plan.item_sd / math.sqrt(plan.items_at(rung))
        return [effect + self.rng.gauss(0.0, plan.expected_seed_sd) for _ in range(count)]


def _study_draws(plan: PowerPlan, rng: random.Random) -> _Draws:
    """Draw one study's item samples; a plan that covers seeds only draws none."""
    if plan.item_sd is None:
        return _Draws(rng, _ItemSample(), _ItemSample())
    return _Draws(rng, _item_sample(plan.items_at(plan.rungs[0]), rng), _item_sample(plan.held_out_items, rng))


def _counting_items(plan: PowerPlan, rung: Rung, analysis: EffectEstimate, draws: _Draws) -> EffectEstimate:
    """Return a rung's estimate with the interval the runner uses when the claim counts seeds and items."""
    if plan.item_sd is None:
        return analysis
    items = plan.items_at(rung)
    shift = -math.frexp(max(plan.smallest_effect, plan.item_sd, analysis.unit_sd))[1]
    unit_sd, item_sd = math.ldexp(analysis.unit_sd, shift), math.ldexp(plan.item_sd, shift)
    terms = (unit_sd**2 / analysis.n_units, item_sd**2 * draws.sample(rung).spread / items, 0.0)
    estimate = math.ldexp(analysis.estimate, shift)
    interval = interval_from_terms(estimate, terms, analysis.n_units, items, confidence=1.0 - plan.alpha)
    return replace(analysis, ci_low=math.ldexp(interval.ci_low, -shift), ci_high=math.ldexp(interval.ci_high, -shift))


@lru_cache(maxsize=256)
def _critical(seeds: int, alpha: float) -> float:
    """Return the two-sided t critical value for one seed count."""
    return t_quantile(1.0 - alpha / 2.0, seeds - 1)


def _analysis(values: list[float], alpha: float) -> EffectEstimate:
    """Return the paired t interval for one rung's seed means."""
    count = len(values)
    estimate = statistics.fmean(values)
    unit_sd = sample_sd(values) if count > 1 else 0.0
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
    needed = seeds_for_power(plan.smallest_effect, sd, alpha=plan.alpha, target_power=plan.target_power)
    return not fits(needed, cap)


def _confirmed(plan: PowerPlan, analysis: EffectEstimate, trend: list[TrendPoint]) -> bool:
    """Apply the confirm rung's declared-SD power check and the declared confirm tests."""
    planning_sd = plan.expected_seed_sd * plan.sd_safety_margin
    needed = seeds_for_power(plan.smallest_effect, planning_sd, alpha=plan.alpha, target_power=plan.target_power)
    if not fits(needed, analysis.n_units) or analysis.ci_low <= 0.0:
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
    draws: _Draws,
) -> tuple[EffectEstimate, GateAction]:
    """Gate one screen or scale rung, extending up to its cap."""
    while True:
        analysis = _analysis(values, plan.alpha)
        gated = _counting_items(plan, rung, analysis, draws) if index == 0 else analysis
        decision = decide_gate(
            replace(analysis, ci_high=max(analysis.ci_high, gated.ci_high)),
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
        values.extend(draws.seed_values(plan, rung, target - len(values)))


def _one_study(plan: PowerPlan, seeds: int | None, caps: list[int], rng: random.Random) -> bool:
    """Run one simulated study and return whether it confirms."""
    trend: list[TrendPoint] = []
    measured_sd: float | None = None
    draws = _study_draws(plan, rng)
    for index, rung in enumerate(plan.rungs):
        if _power_stopped(plan, measured_sd, caps[index]):
            return False
        values = draws.seed_values(plan, rung, rung.seeds if seeds is None else seeds)
        if rung.role == "confirm":
            return _confirmed(plan, _counting_items(plan, rung, _analysis(values, plan.alpha), draws), trend)
        analysis, action = _screen(plan, rung, index, values, caps[index], trend, draws)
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
