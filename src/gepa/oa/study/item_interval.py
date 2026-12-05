"""An interval that also counts the choice of evaluation items.

A rung's paired t interval treats each seed as one number, so it covers how
much the result moves from seed to seed on the items that were evaluated. It
says nothing about how the result would move with a different sample of items.

When every run records one score per item, the improvements form a table with
one row per seed and one column per item. Seeds and items are then two crossed
sources of variation, and the variance of the overall mean is::

    variance of seed means / seeds + variance of item means / items - residual variance / (seeds * items)

The residual term is subtracted because both of the first two terms already
contain it once. The interval uses a Student t quantile with the smaller of the
two counts minus one degrees of freedom, and is never narrower than the
seed-only interval's standard error allows.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from gepa.oa.study.tdist import t_quantile


@dataclass(frozen=True)
class ItemInterval:
    """The mean improvement and an interval that covers both seeds and evaluation items."""

    estimate: float
    ci_low: float
    ci_high: float
    seeds: int
    items: int


def _residual_variance(rows: Sequence[Sequence[float]], seed_means: list[float], item_means: list[float]) -> float:
    """Return the variance left after removing each seed's and each item's own mean."""
    grand = statistics.fmean(seed_means)
    total = math.fsum(
        (value - seed_mean - item_mean + grand) ** 2
        for row, seed_mean in zip(rows, seed_means, strict=True)
        for value, item_mean in zip(row, item_means, strict=True)
    )
    return total / ((len(seed_means) - 1) * (len(item_means) - 1))


def seed_item_interval(rows: Sequence[Sequence[float]], *, confidence: float = 0.95) -> ItemInterval | None:
    """Return the seed-and-item interval for per-seed rows of per-item improvements, or None for a ragged table."""
    seeds = len(rows)
    items = len(rows[0]) if rows else 0
    if seeds < 2 or items < 2 or any(len(row) != items for row in rows):
        return None
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    seed_means = [statistics.fmean(row) for row in rows]
    item_means = [statistics.fmean(column) for column in zip(*rows, strict=True)]
    seed_term = statistics.variance(seed_means) / seeds
    item_term = statistics.variance(item_means) / items
    residual_term = _residual_variance(rows, seed_means, item_means) / (seeds * items)
    variance = max(seed_term, seed_term + item_term - residual_term)
    estimate = statistics.fmean(seed_means)
    half_width = t_quantile(1.0 - (1.0 - confidence) / 2.0, min(seeds, items) - 1) * math.sqrt(variance)
    return ItemInterval(estimate, estimate - half_width, estimate + half_width, seeds, items)
