"""Static plan checks that run when a Study is constructed."""

from __future__ import annotations

import warnings
from itertools import pairwise
from typing import TYPE_CHECKING

from gepa.oa.study.stats import required_sample_size

if TYPE_CHECKING:
    from gepa.oa.study.entities import Split
    from gepa.oa.study.spec import Study


def _split_keys(split: Split) -> list[str]:
    """Return the declared cluster key or item identity for every split item."""
    keys: list[str] = []
    for item in split.items:
        if split.cluster_key is not None:
            value = item.get(split.cluster_key) if isinstance(item, dict) else getattr(item, split.cluster_key, None)
            if value is not None:
                keys.append(str(value))
                continue
        keys.append(repr(item))
    return keys


def _max_expected_seed_sd(study: Study, max_seeds: int) -> float:
    """Return the largest prior SD that still fits the seed cap."""
    low, high = 1e-9, study.claim.smallest_effect * 10.0
    for _ in range(80):
        middle = (low + high) / 2.0
        needed = required_sample_size(
            study.claim.smallest_effect,
            middle,
            alpha=study.claim.alpha,
            target_power=study.claim.target_power,
        )
        if needed <= max_seeds:
            low = middle
        else:
            high = middle
    return low


def _check_power(study: Study, max_seeds: int) -> None:
    """Reject a claim whose power target cannot fit the seed cap."""
    needed = required_sample_size(
        study.claim.smallest_effect,
        study.claim.expected_seed_sd,
        alpha=study.claim.alpha,
        target_power=study.claim.target_power,
    )
    if needed <= max_seeds:
        return
    maximum = _max_expected_seed_sd(study, max_seeds)
    raise ValueError(
        f"claim cannot be confirmed with this ladder: smallest_effect={study.claim.smallest_effect:g} at power "
        f"{study.claim.target_power:g} needs expected_seed_sd <= {maximum:.4g} with {max_seeds} seeds, "
        f"but expected_seed_sd={study.claim.expected_seed_sd:g}. Raise seeds to {needed}, raise smallest_effect, or lower expected_seed_sd."
    )


def _check_budget(study: Study) -> None:
    """Reject a budget that cannot reach the confirm rung."""
    budget = study.ladder.budget
    total = sum(rung.full_cost for rung in study.ladder.rungs)
    if budget is None or total <= budget:
        return
    partial = 0.0
    for rung in study.ladder.rungs[:-1]:
        partial += rung.full_cost
    raise ValueError(
        f"budget {budget:g} cannot reach the confirm rung: the rung costs sum to {total:g}. "
        f"CONFIRMED and REFUTED are unreachable; the run will stop after spending {partial:g}. "
        f"Raise the budget to {total:g} or drop a rung."
    )


def _check_splits(study: Study) -> None:
    """Reject search and confirm splits that overlap."""
    search = set(_split_keys(study.splits.search))
    confirm = set(_split_keys(study.splits.confirm))
    overlap = sorted(search & confirm)
    if overlap:
        raise ValueError(
            f"search and confirm splits overlap on {len(overlap)} items, for example {overlap[0]!r}. "
            "The confirm split must be held out."
        )


def _warn_costs(study: Study) -> None:
    """Warn when a later rung costs less than an earlier rung."""
    for earlier, later in pairwise(study.ladder.rungs):
        if later.cost < earlier.cost:
            warnings.warn(
                f"rung {later.label} costs less than {earlier.label}; check that the ladder buys more compute",
                stacklevel=3,
            )


def validate_study(study: Study) -> None:
    """Run every static plan check, with messages that name the fix."""
    max_seeds = study.ladder.rungs[-1].seeds
    _check_power(study, max_seeds)
    _check_budget(study)
    _check_splits(study)
    _warn_costs(study)
