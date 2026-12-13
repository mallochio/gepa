"""Shared statistical estimate types and the sample standard deviation every interval uses."""

from __future__ import annotations

import math
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass


def sample_sd(values: Sequence[float]) -> float:
    """Return the sample standard deviation at any unit of the scores.

    Python 3.10's ``statistics.stdev`` rounds the variance to a float before its square root, so scores
    near 1e-170 give 0 and scores near 1e300 overflow. There the values are scaled by a power of two,
    which is exact, before ``stdev`` and scaled back after. Later versions take the root exactly and
    are called unchanged.
    """
    if sys.version_info >= (3, 11):
        return statistics.stdev(values)
    largest = max(abs(float(value)) for value in values)
    if largest == 0.0 or not math.isfinite(largest):
        return statistics.stdev(values)
    exponent = math.frexp(largest)[1]
    return math.ldexp(statistics.stdev([math.ldexp(float(value), -exponent) for value in values]), exponent)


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
