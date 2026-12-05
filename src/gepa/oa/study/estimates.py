"""Shared statistical estimate types."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EffectEstimate:
    """A point estimate and two-sided confidence interval.

    Attributes:
        estimate: Mean paired difference (treatment minus baseline) or the
            direction-adjusted improvement.
        ci_low: Lower confidence bound.
        ci_high: Upper confidence bound.
        n_units: Number of independent resampling units.
        unit_sd: Sample standard deviation of the resampling units.
    """

    estimate: float
    ci_low: float
    ci_high: float
    n_units: int
    unit_sd: float
