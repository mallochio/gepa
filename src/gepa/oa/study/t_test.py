"""Paired t-test used by the confirm rung."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence

from gepa.oa.study.estimates import EffectEstimate, sample_sd
from gepa.oa.study.tdist import t_quantile


def mean_t_test(values: Sequence[float], *, confidence: float = 0.95) -> EffectEstimate:
    """Return a one-sample t interval for the mean of independent units."""
    if len(values) < 2:
        raise ValueError("mean t-test needs at least two units")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    count = len(values)
    estimate = statistics.fmean(values)
    unit_sd = sample_sd(values)
    standard_error = unit_sd / math.sqrt(count)
    critical = t_quantile(1.0 - (1.0 - confidence) / 2.0, count - 1)
    return EffectEstimate(
        estimate=estimate,
        ci_low=estimate - critical * standard_error,
        ci_high=estimate + critical * standard_error,
        n_units=count,
        unit_sd=unit_sd,
    )


def paired_t_test(
    baseline: Sequence[float],
    treatment: Sequence[float],
    *,
    confidence: float = 0.95,
) -> EffectEstimate:
    """Return a paired t interval for the mean treatment-minus-baseline difference.

    The t interval has exact coverage under normal paired differences and is
    more conservative than a six-unit percentile bootstrap in small samples.
    """
    if len(baseline) != len(treatment):
        raise ValueError("baseline and treatment must have equal length")
    if len(baseline) < 2:
        raise ValueError("paired t-test needs at least two pairs")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    deltas = [treat - base for base, treat in zip(baseline, treatment, strict=True)]
    return mean_t_test(deltas, confidence=confidence)


def one_sided_null_rate(alpha: float) -> float:
    """Return the exact t-test one-sided false-positive rate under the null."""
    return alpha / 2.0
