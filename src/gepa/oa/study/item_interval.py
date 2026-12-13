"""An interval that also counts the choice of evaluation items.

A rung's paired t interval treats each seed as one number, so it covers how
much the result moves from seed to seed on the items that were evaluated. It
says nothing about how the result would move with a different sample of items.

When every run records one score per item, the improvements form a table with
one row per seed and one column per item. Seeds and items are then two crossed
sources of variation, and the variance of the overall mean is::

    variance of seed means / seeds + variance of item means / items - residual variance / (seeds * items)

The residual term is subtracted because both of the first two terms already
contain it once. That unbiased estimate can fall far below the truth, even to
zero, when the seed means and the item means happen to agree while the cells
vary a lot, as when two arms trade off which items each seed improves. The true
variance of the mean is at least each of its parts, the seed term, the item term,
and the residual term, so the interval uses the largest of the estimate and
those three. That costs some width on average and moves smoothly with the data,
with no threshold for a rounding error to step over. The three terms rest on different amounts of data, so the
Student t quantile uses Satterthwaite's degrees of freedom: the squared
variance over the sum of each squared term divided by its own degrees of
freedom, rounded down and never below the smaller of the two counts minus one.
The interval is never narrower than the seed-only interval, so counting the
items can withhold a verdict and can never grant one.

A claim declared with ``Claim(covers="seeds_and_items")`` is decided by this
interval; the summary reports it whenever item scores were recorded.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from gepa.oa.study.item_scores import item_improvements
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.tdist import t_quantile

if TYPE_CHECKING:
    from gepa.oa.study.spec import Study

SEEDS_AND_ITEMS = "seeds_and_items"


@dataclass(frozen=True)
class ItemInterval:
    """The mean improvement and an interval that covers both seeds and evaluation items."""

    estimate: float
    ci_low: float
    ci_high: float
    seeds: int
    items: int
    degrees_of_freedom: int


def _residual_variance(rows: Sequence[Sequence[float]], seed_means: list[float], item_means: list[float]) -> float:
    """Return the variance left after removing each seed's and each item's own mean."""
    grand = statistics.fmean(seed_means)
    total = math.fsum(
        (value - seed_mean - item_mean + grand) ** 2
        for row, seed_mean in zip(rows, seed_means, strict=True)
        for value, item_mean in zip(row, item_means, strict=True)
    )
    return total / ((len(seed_means) - 1) * (len(item_means) - 1))


def _degrees_of_freedom(terms: tuple[float, float, float], variance: float, seeds: int, items: int) -> int:
    """Return Satterthwaite's degrees of freedom for the combined variance, at least the smaller count minus one."""
    seed_term, item_term, residual_term = terms
    spread = seed_term**2 / (seeds - 1) + item_term**2 / (items - 1) + residual_term**2 / ((seeds - 1) * (items - 1))
    floor = min(seeds, items) - 1
    if spread <= 0.0:
        return floor
    return max(floor, min(seeds + items - 2, math.floor(variance**2 / spread)))


def interval_from_terms(
    estimate: float, terms: tuple[float, float, float], seeds: int, items: int, *, confidence: float = 0.95
) -> ItemInterval:
    """Return the interval from the seed, item, and residual variance terms of the overall mean."""
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    seed_term, item_term, residual_term = terms
    variance = max(seed_term + item_term - residual_term, *terms)
    freedom = _degrees_of_freedom(terms, variance, seeds, items)
    quantile = 1.0 - (1.0 - confidence) / 2.0
    seed_only = t_quantile(quantile, seeds - 1) * math.sqrt(seed_term)
    half_width = max(seed_only, t_quantile(quantile, freedom) * math.sqrt(variance))
    return ItemInterval(estimate, estimate - half_width, estimate + half_width, seeds, items, freedom)


def seed_item_interval(rows: Sequence[Sequence[float]], *, confidence: float = 0.95) -> ItemInterval | None:
    """Return the seed-and-item interval for per-seed rows of per-item improvements, or None for a ragged table.

    The table is first scaled by a power of two so its largest value lies in [0.5, 1), which is exact in floating
    point, and the bounds are scaled back. Scores of any size then give the same interval up to that scale, and
    squared terms cannot underflow to zero or overflow.
    """
    seeds = len(rows)
    items = len(rows[0]) if rows else 0
    if seeds < 2 or items < 2 or any(len(row) != items for row in rows):
        return None
    largest = max(abs(value) for row in rows for value in row)
    shift = -math.frexp(largest)[1] if largest > 0 else 0
    scaled = [[math.ldexp(value, shift) for value in row] for row in rows]
    seed_means = [statistics.fmean(row) for row in scaled]
    item_means = [statistics.fmean(column) for column in zip(*scaled, strict=True)]
    terms = (
        statistics.variance(seed_means) / seeds,
        statistics.variance(item_means) / items,
        _residual_variance(scaled, seed_means, item_means) / (seeds * items),
    )
    interval = interval_from_terms(statistics.fmean(seed_means), terms, seeds, items, confidence=confidence)
    low, estimate, high = (
        math.ldexp(value, -shift) for value in (interval.ci_low, interval.estimate, interval.ci_high)
    )
    return replace(interval, estimate=estimate, ci_low=low, ci_high=high)


def rung_item_interval(study: Study, ledger: Ledger, rung: Rung) -> ItemInterval | None:
    """Return one rung's seed-and-item interval from the ledger, or None when item scores are missing or ragged."""
    return seed_item_interval(item_improvements(study, ledger, rung), confidence=1.0 - study.claim.alpha)
