"""Synthetic truths and one-study simulation for the growing-effect gate."""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from gepa.oa.study.estimates import EffectEstimate
from gepa.oa.study.gates import EffectType, GateAction, GateConfig, Verdict, decide_gate
from gepa.oa.study.stats import required_sample_size
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.t_test import mean_t_test
from gepa.oa.study.trend import TrendPoint, fit_trend

DEFAULT_ALPHA = 0.05
DEFAULT_TARGET_POWER = 0.8
DEFAULT_SMALLEST_EFFECT = 0.1
DEFAULT_ITEM_SD = 0.05
DEFAULT_ITEMS_PER_SEED = 10
DEFAULT_REFERENCE_SCALE = 4.0
DEFAULT_GROWTH_EXPONENT = 0.5


@dataclass(frozen=True)
class TrendConfig:
    """The claim and test settings shared by every simulated truth."""

    smallest_effect: float = DEFAULT_SMALLEST_EFFECT
    alpha: float = DEFAULT_ALPHA
    target_power: float = DEFAULT_TARGET_POWER
    sd_safety_margin: float = 1.05
    growth_exponent: float = DEFAULT_GROWTH_EXPONENT
    reference_scale: float = DEFAULT_REFERENCE_SCALE
    item_sd: float = DEFAULT_ITEM_SD
    items_per_seed: int = DEFAULT_ITEMS_PER_SEED

    def gate(self, rung: Rung) -> GateConfig:
        """Return the gate settings the runner would use for one rung."""
        return GateConfig(
            smallest_effect=self.smallest_effect,
            alpha=self.alpha,
            target_power=self.target_power,
            sd_safety_margin=self.sd_safety_margin,
            max_seeds=rung.cap,
            effect_type=EffectType.GROWS,
            reference_scale=self.reference_scale,
            growth_exponent=self.growth_exponent,
        )


@dataclass(frozen=True)
class TrendTruth:
    """A known effect curve used to draw paired rung samples."""

    name: str
    magnitude: float
    exponent: float
    seed_sd: float
    item_sd: float
    reference_scale: float
    items_per_seed: int

    def effect_at(self, scale: float) -> float:
        """Return the true effect at a compute scale."""
        return self.magnitude * (scale / self.reference_scale) ** self.exponent

    def cluster_sd(self) -> float:
        """Return the standard deviation of one seed cluster's mean."""
        return math.sqrt(self.seed_sd**2 + self.item_sd**2 / self.items_per_seed)


@dataclass(frozen=True)
class TrendOutcome:
    """One simulated study's terminal verdict and the path to it."""

    verdict: Verdict
    reached_confirm: bool
    confirm_passed: bool
    trend_killed: bool
    killed: bool
    unaffordable: bool

    @property
    def confirmed(self) -> bool:
        """Return whether the study ended CONFIRMED."""
        return self.verdict is Verdict.CONFIRMED


def default_rungs(seeds: int = 10) -> tuple[Rung, ...]:
    """Return a screen, scale, and confirm ladder with a fixed seed cap."""
    examples = seeds * DEFAULT_ITEMS_PER_SEED
    return (
        Rung("screen", 1.0, examples, seeds, 1.0, "screen"),
        Rung("scale", 2.0, examples, seeds, 2.0, "scale"),
        Rung("confirm", DEFAULT_REFERENCE_SCALE, examples, seeds, 4.0, "confirm"),
    )


def _seed_sd(ratio: float, config: TrendConfig) -> float:
    """Return the seed shock SD that makes the cluster SD the requested ratio."""
    target = ratio * config.smallest_effect
    variance = target * target - config.item_sd * config.item_sd / config.items_per_seed
    return math.sqrt(max(0.0, variance))


def make_truth(name: str, ratio: float, config: TrendConfig) -> TrendTruth:
    """Build one named truth at a paired per-seed SD ratio."""
    exponents = {"grows": config.growth_exponent, "flat": 0.0, "shrinks": -config.growth_exponent, "null": 0.0}
    magnitude = 0.0 if name == "null" else config.smallest_effect
    return TrendTruth(
        name=name,
        magnitude=magnitude,
        exponent=exponents[name],
        seed_sd=_seed_sd(ratio, config),
        item_sd=config.item_sd,
        reference_scale=config.reference_scale,
        items_per_seed=config.items_per_seed,
    )


def _analyze(truth: TrendTruth, rung: Rung, rng: random.Random, alpha: float) -> EffectEstimate:
    """Draw one rung and return the paired t interval over seed clusters."""
    shocks = [rng.gauss(0.0, truth.seed_sd) for _ in range(rung.cap)]
    effect = truth.effect_at(rung.scale)
    grouped: list[list[float]] = [[] for _ in range(rung.cap)]
    for item in range(rung.examples):
        delta = effect + shocks[item % rung.cap] + rng.gauss(0.0, truth.item_sd)
        grouped[item % rung.cap].append(delta)
    return mean_t_test([statistics.fmean(values) for values in grouped], confidence=1.0 - alpha)


def _outcome(
    verdict: Verdict, *, reached: bool, confirm_passed: bool = False, trend_killed: bool = False
) -> TrendOutcome:
    """Build one outcome from a terminal verdict."""
    return TrendOutcome(
        verdict=verdict,
        reached_confirm=reached,
        confirm_passed=confirm_passed,
        trend_killed=trend_killed,
        killed=verdict is Verdict.KILLED,
        unaffordable=verdict is Verdict.UNAFFORDABLE,
    )


def _confirm(
    analysis: EffectEstimate,
    rung: Rung,
    declared_sd: float,
    config: TrendConfig,
    last_sd: float,
    trend: Sequence[TrendPoint],
) -> TrendOutcome:
    """Apply the runner's power check, paired t rule, and growth test."""
    measured = max(declared_sd, last_sd) * config.sd_safety_margin
    needed = required_sample_size(
        config.smallest_effect, measured, alpha=config.alpha, target_power=config.target_power
    )
    if needed > rung.cap:
        return _outcome(Verdict.UNAFFORDABLE, reached=True)
    if analysis.ci_low <= 0.0:
        verdict = Verdict.REFUTED if analysis.ci_high < 0.0 else Verdict.INCONCLUSIVE
        return _outcome(verdict, reached=True)
    fit = fit_trend([*trend, TrendPoint(rung.scale, analysis)], confidence=1.0 - config.alpha)
    if fit is None:
        return _outcome(Verdict.INCONCLUSIVE, reached=True, confirm_passed=True)
    if fit.ci_low > 0.0:
        return _outcome(Verdict.CONFIRMED, reached=True, confirm_passed=True)
    if fit.ci_high <= 0.0:
        return _outcome(Verdict.KILLED, reached=True, confirm_passed=True, trend_killed=True)
    return _outcome(Verdict.INCONCLUSIVE, reached=True, confirm_passed=True)


def simulate(truth: TrendTruth, rungs: Sequence[Rung], config: TrendConfig, rng: random.Random) -> TrendOutcome:
    """Walk one study through the real gate and return its outcome."""
    declared = truth.cluster_sd()
    trend: list[TrendPoint] = []
    last_sd = declared
    for index, rung in enumerate(rungs):
        analysis = _analyze(truth, rung, rng, config.alpha)
        if rung.role == "confirm":
            return _confirm(analysis, rung, declared, config, last_sd, trend)
        decision = decide_gate(
            analysis,
            scale=rung.scale,
            config=config.gate(rung),
            design_sd=declared,
            has_next_rung=index + 1 < len(rungs),
            next_rung_affordable=True,
            first_screen=index == 0,
            trend=tuple(trend),
        )
        if decision.action is GateAction.KILL:
            trend_killed = "growing-effect trend" in decision.reason
            return _outcome(Verdict.KILLED, reached=False, trend_killed=trend_killed)
        if decision.action is GateAction.UNAFFORDABLE:
            return _outcome(Verdict.UNAFFORDABLE, reached=False, trend_killed=False)
        trend.append(TrendPoint(rung.scale, analysis))
        last_sd = analysis.unit_sd
    return _outcome(Verdict.INCONCLUSIVE, reached=False, trend_killed=False)
