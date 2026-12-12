"""Slope test for effects that are declared to grow with compute.

The test fits a straight line through the rung-level effect estimates against
the natural log of each rung's compute scale. A growing effect has a positive
slope: each extra unit of log compute buys a larger effect. A flat effect has a
slope of zero, and a shrinking effect has a negative slope.

Each rung contributes one point and its standard error. The standard error is
the paired standard deviation divided by the square root of the number of
units, which is the same quantity the paired t interval uses. The slope's
confidence interval uses a Student t quantile with the smallest rung's degrees
of freedom, so a noisy early rung widens the interval rather than being hidden
by a precise later one.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Sequence

from gepa.oa.study.estimates import EffectEstimate
from gepa.oa.study.tdist import t_quantile

_NORMAL = statistics.NormalDist()


@dataclass(frozen=True)
class TrendPoint:
    """One rung's effect estimate at a compute scale."""

    scale: float
    estimate: EffectEstimate

    def __post_init__(self) -> None:
        """Reject a non-positive scale, too few units, or a negative SD."""
        if self.scale <= 0:
            raise ValueError(f"trend scale must be positive, got {self.scale}")
        if self.estimate.n_units < 2:
            raise ValueError(f"a trend point needs at least two units, got {self.estimate.n_units}")
        if self.estimate.unit_sd < 0:
            raise ValueError(f"a trend point needs a non-negative unit_sd, got {self.estimate.unit_sd}")


@dataclass(frozen=True)
class TrendFit:
    """The fitted slope of effect against log compute and its interval."""

    slope: float
    ci_low: float
    ci_high: float
    rungs: int


def _weighted_slope(xs: Sequence[float], ys: Sequence[float], ses: Sequence[float]) -> tuple[float, float]:
    """Return the weighted least-squares slope and its standard error.

    The standard errors are first scaled by a power of two, which is exact, so their squares cannot underflow.
    """
    shift = -math.frexp(max(ses))[1]
    slope, standard_error = _scaled_slope(xs, ys, [math.ldexp(se, shift) for se in ses])
    return slope, math.ldexp(standard_error, -shift)


def _scaled_slope(xs: Sequence[float], ys: Sequence[float], ses: Sequence[float]) -> tuple[float, float]:
    """Return the weighted least-squares slope and its standard error for standard errors near one."""
    weights = [1.0 / (se * se) for se in ses]
    total = math.fsum(weights)
    xbar = math.fsum(weight * x for weight, x in zip(weights, xs, strict=True)) / total
    sxx = math.fsum(weight * (x - xbar) ** 2 for weight, x in zip(weights, xs, strict=True))
    if sxx <= 0.0:
        raise ValueError("a trend needs at least two different compute scales")
    slope = math.fsum(weight * (x - xbar) * y for weight, x, y in zip(weights, xs, ys, strict=True)) / sxx
    return slope, 1.0 / math.sqrt(sxx)


def fit_trend(points: Sequence[TrendPoint], *, confidence: float = 0.95) -> TrendFit | None:
    """Fit the slope of effect against log compute, or return None without two usable rungs."""
    if len(points) < 2:
        return None
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    xs = [math.log(point.scale) for point in points]
    ys = [point.estimate.estimate for point in points]
    ses = [point.estimate.unit_sd / math.sqrt(point.estimate.n_units) for point in points]
    if len(set(xs)) < 2 or any(se <= 0.0 for se in ses):
        return None
    slope, standard_error = _weighted_slope(xs, ys, ses)
    degrees = min(point.estimate.n_units for point in points) - 1
    critical = t_quantile(1.0 - (1.0 - confidence) / 2.0, degrees)
    half_width = critical * standard_error
    return TrendFit(slope, slope - half_width, slope + half_width, len(points))


@dataclass(frozen=True)
class GrowthPower:
    """The expected slope, its standard error, and the growth test's power."""

    slope: float
    standard_error: float
    power: float
    required_seeds: int | None
    rungs: int


def growth_power(
    effects: Sequence[float],
    scales: Sequence[float],
    seeds: int,
    sd: float,
    *,
    alpha: float = 0.05,
    target_power: float = 0.8,
) -> GrowthPower | None:
    """Return the growth test's power under a declared power-law effect.

    All rungs are assumed to use ``seeds`` units and the same per-unit SD. The
    power is the probability that the slope's two-sided interval lies entirely
    above zero, approximated with the normal distribution. The required seed
    count assumes the same count at every rung.
    """
    if len(effects) != len(scales) or len(effects) < 2 or seeds < 2 or sd <= 0:
        return None
    xs = [math.log(scale) for scale in scales]
    xbar = math.fsum(xs) / len(xs)
    sxx = math.fsum((x - xbar) ** 2 for x in xs)
    if sxx <= 0.0:
        return None
    slope = math.fsum((x - xbar) * effect for x, effect in zip(xs, effects, strict=True)) / sxx
    standard_error = sd / math.sqrt(seeds * sxx)
    critical = t_quantile(1.0 - alpha / 2.0, seeds - 1)
    power = _NORMAL.cdf(slope / standard_error - critical)
    signal = slope * math.sqrt(sxx) / sd
    required = _required_growth_seeds(signal, alpha, target_power) if signal > 0.0 else None
    return GrowthPower(slope, standard_error, power, required, len(effects))


def _required_growth_seeds(signal: float, alpha: float, target_power: float) -> int | None:
    """Return the seeds per rung needed to reach the growth power target."""
    critical = _NORMAL.inv_cdf(1.0 - alpha / 2.0)
    start = max(2, math.ceil(((critical + _NORMAL.inv_cdf(target_power)) / signal) ** 2))
    for seeds in range(start, 10_000_001):
        margin = signal * math.sqrt(seeds) - t_quantile(1.0 - alpha / 2.0, seeds - 1)
        if _NORMAL.cdf(margin) >= target_power:
            return seeds
    return None
