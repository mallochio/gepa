"""Independent normal-approximation rates for the simulated ladder."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from gepa.oa.study.synthetic import Rung, SyntheticEffect, SyntheticEvaluator

_NORMAL = statistics.NormalDist()


@dataclass(frozen=True)
class AnalyticConfig:
    """The claim and ladder settings needed for the analytic column."""

    smallest_effect: float
    alpha: float
    target_power: float
    max_seeds: int
    power_check_inflation: float
    screen_kill_all: bool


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


def _screen_rates(effect: float, se: float, smallest_effect: float, z: float) -> tuple[float, float, float]:
    """Return (kill, promote, ambiguous) probabilities for one screen."""
    kill = _clamp(_NORMAL.cdf((smallest_effect - effect) / se - z))
    threshold = max(0.0, smallest_effect - z * se)
    promote = _clamp(1.0 - _NORMAL.cdf((threshold - effect) / se))
    return kill, promote, max(0.0, 1.0 - kill - promote)


def _normal_sample_size(effect: float, sd: float, *, alpha: float, target_power: float, max_n: int) -> int:
    """Independent normal-approximation sample size for the analytic column."""
    z_alpha = _NORMAL.inv_cdf(1.0 - alpha / 2.0)
    z_power = _NORMAL.inv_cdf(target_power)
    needed = max(2, math.ceil(((z_alpha + z_power) * sd / effect) ** 2))
    return min(needed, max_n + 1)


def _scale_terms(
    effect: SyntheticEffect,
    scale: Rung | None,
    *,
    smallest_effect: float,
    z: float,
    screen_kill_all: bool,
) -> tuple[float, float, float, float]:
    """Return second-screen kill, promote, ambiguous, and null-promote rates."""
    if scale is None:
        return 0.0, 1.0, 0.0, 1.0
    evaluator = SyntheticEvaluator(effect)
    se = evaluator.design_sd(scale) / math.sqrt(scale.seeds)
    scale_effect = effect.effect_at(scale.scale)
    if screen_kill_all:
        kill, promote, ambiguous = _screen_rates(scale_effect, se, smallest_effect, z)
        _, promote_null, _ = _screen_rates(0.0, se, smallest_effect, z)
        return kill, promote, ambiguous, promote_null
    promote = _clamp(_NORMAL.cdf(scale_effect / se))
    return 0.0, promote, 1.0 - promote, 0.5


def _confirm_power(
    effect: SyntheticEffect,
    confirm: Rung,
    *,
    smallest_effect: float,
    alpha: float,
    target_power: float,
    max_seeds: int,
    inflation: float,
    z: float,
) -> tuple[float, bool]:
    """Return the affordable confirm power and the affordability flag."""
    evaluator = SyntheticEvaluator(effect)
    sd = evaluator.design_sd(confirm)
    se = sd / math.sqrt(confirm.seeds)
    needed = _normal_sample_size(
        smallest_effect, sd * inflation, alpha=alpha, target_power=target_power, max_n=max_seeds
    )
    affordable = needed <= max_seeds
    power = _clamp(_NORMAL.cdf(effect.effect_at(confirm.scale) / se - z)) if affordable else 0.0
    return power, affordable


def _first_terms(
    effect: SyntheticEffect,
    screen: Rung,
    *,
    smallest_effect: float,
    z: float,
) -> tuple[float, float, float, float]:
    """Return first-screen kill, promote, ambiguous, and null-promote rates."""
    evaluator = SyntheticEvaluator(effect)
    se = evaluator.design_sd(screen) / math.sqrt(screen.seeds)
    kill, promote, ambiguous = _screen_rates(effect.effect_at(screen.scale), se, smallest_effect, z)
    _, promote_null, _ = _screen_rates(0.0, se, smallest_effect, z)
    return kill, promote, ambiguous, promote_null


def _combine(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
    confirm_power: float,
    affordable: bool,
) -> AnalyticRates:
    """Combine screen, scale, and confirm terms into final rates."""
    kill_first, promote_first, ambiguous_first, promote_first_null = first
    kill_second, promote_second, ambiguous_second, promote_second_null = second
    power = promote_first * promote_second * confirm_power
    false_confirmed = promote_first_null * promote_second_null * (0.025 if affordable else 0.0)
    unaffordable = (
        ambiguous_first
        + promote_first * ambiguous_second
        + promote_first * promote_second * (0.0 if affordable else 1.0)
    )
    return AnalyticRates(
        false_confirmed=_clamp(false_confirmed),
        power=_clamp(power),
        screen_kill=_clamp(kill_first + (1.0 - kill_first) * kill_second),
        grows_survival=1.0,
        unaffordable=_clamp(unaffordable),
    )


def analytic_rates(effect: SyntheticEffect, rungs: tuple[Rung, ...], config: AnalyticConfig) -> AnalyticRates:
    """Expected constant-effect rates under a normal approximation."""
    screen = next(rung for rung in rungs if rung.role == "screen")
    confirm = next(rung for rung in rungs if rung.role == "confirm")
    z = _NORMAL.inv_cdf(1.0 - config.alpha / 2.0)
    first = _first_terms(effect, screen, smallest_effect=config.smallest_effect, z=z)
    second = _scale_terms(
        effect,
        next((rung for rung in rungs if rung.role == "scale"), None),
        smallest_effect=config.smallest_effect,
        z=z,
        screen_kill_all=config.screen_kill_all,
    )
    power, affordable = _confirm_power(
        effect,
        confirm,
        smallest_effect=config.smallest_effect,
        alpha=config.alpha,
        target_power=config.target_power,
        max_seeds=config.max_seeds,
        inflation=config.power_check_inflation,
        z=z,
    )
    return _combine(first, second, power, affordable)
