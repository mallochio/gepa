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

    def payload(self) -> dict[str, float | int]:
        """Return the interval as a plain mapping for ledgers and reports."""
        return {
            "estimate": self.estimate,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "n_units": self.n_units,
            "unit_sd": self.unit_sd,
        }
