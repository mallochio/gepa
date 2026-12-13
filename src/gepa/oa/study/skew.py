"""Skew check for the per-seed differences behind a confirm verdict.

The paired t-test is a test of the mean. It keeps its error rate when the
per-seed differences are roughly symmetric, and loses it when a few seeds do
much worse than the rest: the mean can be zero while most seeds show a gain.
No small-sample test of the mean fixes that, so the study measures the skew
and says so.

Skew is the third standardized moment: zero for a symmetric sample, negative
when the long tail points toward harm. Each rung's differences are centred and
scaled on their own, then pooled, so rungs with different effects and noise
share one estimate. The check measures skew two ways:

* around each rung's mean, scaled by its standard deviation, which is the
  sharper measure when many seeds lean one way;
* around each rung's median, scaled by its median absolute deviation, a spread
  that one extreme seed cannot stretch, which is the sharper measure when a
  single seed fails badly.

Either measure flags the sample when it lies beyond its limit. The limits come
from simulated normal differences with the same number of seeds at each rung,
so about 2.5% of well-behaved studies are flagged in each direction, whatever
the ladder's shape.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from gepa.oa.study.estimates import sample_sd
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.pairs import improvements

if TYPE_CHECKING:
    from gepa.oa.study.spec import Study

MIN_PAIRS = 8
FALSE_FLAG_RATE = 0.025
_TRIALS = 4000
_MAD_TO_SD = 1.4826
_MEAN_DEVIATION_TO_SD = 1.2533


@dataclass(frozen=True)
class SkewCheck:
    """The pooled skew of the per-seed improvements, measured two ways, and the limit for each."""

    skew: float
    limit: float
    median_skew: float
    median_limit: float
    pairs: int

    @property
    def toward_harm(self) -> bool:
        """Return whether a few seeds did much worse than the rest."""
        return self.skew <= -self.limit or self.median_skew <= -self.median_limit

    @property
    def toward_benefit(self) -> bool:
        """Return whether a few seeds did much better than the rest."""
        return self.skew >= self.limit or self.median_skew >= self.median_limit

    def numbers(self) -> str:
        """Return both skew measures with their limits."""
        return (
            f"skew {self.skew:+.2f} against a limit of {self.limit:.2f}; around the medians "
            f"{self.median_skew:+.2f} against {self.median_limit:.2f}; {self.pairs} seed pairs"
        )


def _mean_scaled(values: Sequence[float]) -> list[float]:
    """Return one rung's values centred on their mean and scaled by their SD; all zero when they do not vary."""
    spread = sample_sd(values)
    if spread <= 0.0:
        return [0.0] * len(values)
    centre = statistics.fmean(values)
    return [(value - centre) / spread for value in values]


def _median_scaled(values: Sequence[float]) -> list[float]:
    """Return one rung's values centred on their median and scaled by a spread one extreme seed cannot stretch."""
    centre = statistics.median(values)
    deviations = [abs(value - centre) for value in values]
    spread = _MAD_TO_SD * statistics.median(deviations) or _MEAN_DEVIATION_TO_SD * statistics.fmean(deviations)
    if spread <= 0.0:
        return [0.0] * len(values)
    return [(value - centre) / spread for value in values]


def _third_moment(residuals: Sequence[float]) -> float:
    """Return the third standardized moment of pooled residuals, or zero when they do not vary."""
    count = len(residuals)
    second = math.fsum(residual * residual for residual in residuals) / count
    if second <= 0.0:
        return 0.0
    return math.fsum(residual**3 for residual in residuals) / count / second**1.5


def _measures(groups: Sequence[Sequence[float]]) -> tuple[float, float]:
    """Return the pooled skew around the rung means and around the rung medians."""
    around_means = [residual for group in groups for residual in _mean_scaled(group)]
    around_medians = [residual for group in groups for residual in _median_scaled(group)]
    return _third_moment(around_means), _third_moment(around_medians)


@lru_cache(maxsize=256)
def _limits(sizes: tuple[int, ...]) -> tuple[float, float]:
    """Return each measure's limit: the size that normal differences at these rung sizes exceed 2.5% of the time.

    Half of those exceed it in each direction, so the two measures together flag a normal sample toward harm at
    most ``FALSE_FLAG_RATE`` of the time. The simulation is seeded, so the same rung sizes always give the same
    limits.
    """
    rng = random.Random(0)
    draws = [_measures([[rng.gauss(0.0, 1.0) for _ in range(size)] for size in sizes]) for _ in range(_TRIALS)]
    index = math.ceil(_TRIALS * (1.0 - FALSE_FLAG_RATE)) - 1
    around_means = sorted(abs(draw[0]) for draw in draws)
    around_medians = sorted(abs(draw[1]) for draw in draws)
    return around_means[index], around_medians[index]


def pooled_skew(groups: Sequence[Sequence[float]]) -> SkewCheck | None:
    """Return the pooled skew of several rungs' differences, or None with fewer than ``MIN_PAIRS`` pairs that vary."""
    usable = [list(group) for group in groups if len(group) >= 2]
    pairs = sum(len(group) for group in usable)
    if pairs < MIN_PAIRS or all(max(group) == min(group) for group in usable):
        return None
    skew, median_skew = _measures(usable)
    limit, median_limit = _limits(tuple(sorted(len(group) for group in usable)))
    return SkewCheck(skew, limit, median_skew, median_limit, pairs)


def observed_skew(study: Study, ledger: Ledger) -> SkewCheck | None:
    """Return the pooled skew of every counted seed pair in the ledger."""
    return pooled_skew([improvements(study, ledger, rung) for rung in study.ladder.rungs])


def skew_line(check: SkewCheck | None) -> str:
    """Return one plain sentence about the measured skew."""
    if check is None:
        return f"Skew: not checked; it needs at least {MIN_PAIRS} seed pairs whose differences vary."
    if check.toward_harm:
        return (
            f"Skew: WARNING, a few seeds did much worse than the rest ({check.numbers()}). "
            "The paired t-test is unreliable for such data; read the per-seed differences before trusting the mean."
        )
    if check.toward_benefit:
        return (
            f"Skew: a few seeds did much better than the rest ({check.numbers()}). "
            "The mean leans on those seeds; a REFUTED verdict is unreliable for such data."
        )
    return f"Skew: the per-seed differences look roughly symmetric ({check.numbers()})."
