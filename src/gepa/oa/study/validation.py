"""Static plan checks that run when a Study is constructed."""

from __future__ import annotations

import warnings
from itertools import pairwise
from typing import TYPE_CHECKING

from gepa.oa.study.preflight.core import near_duplicates, split_keys
from gepa.oa.study.stats import MAX_SAMPLE_SIZE, fits, seeds_for_power

if TYPE_CHECKING:
    from gepa.oa.study.spec import Study


def _max_expected_seed_sd(study: Study, max_seeds: int) -> float:
    """Return the largest declared SD that still fits the seed cap after the safety margin."""
    low, high = 0.0, study.claim.smallest_effect * 10.0
    for _ in range(80):
        middle = (low + high) / 2.0
        needed = seeds_for_power(
            study.claim.smallest_effect,
            middle * study.claim.sd_safety_margin,
            alpha=study.claim.alpha,
            target_power=study.claim.target_power,
        )
        if fits(needed, max_seeds):
            low = middle
        else:
            high = middle
    return low


def _check_power(study: Study, max_seeds: int) -> None:
    """Reject a claim whose power target cannot fit the seed cap.

    The confirm rung checks power at ``expected_seed_sd * sd_safety_margin``, so this check uses the same SD.
    """
    needed = seeds_for_power(
        study.claim.smallest_effect,
        study.claim.expected_seed_sd * study.claim.sd_safety_margin,
        alpha=study.claim.alpha,
        target_power=study.claim.target_power,
    )
    if fits(needed, max_seeds):
        return
    maximum = _max_expected_seed_sd(study, max_seeds)
    raise_seeds = f"Raise seeds to {needed}, " if needed <= MAX_SAMPLE_SIZE else "No seed count is enough; "
    raise ValueError(
        f"claim cannot be confirmed with this ladder: smallest_effect={study.claim.smallest_effect:g} at power "
        f"{study.claim.target_power:g} needs expected_seed_sd <= {maximum:.4g} with {max_seeds} seeds, "
        f"but expected_seed_sd={study.claim.expected_seed_sd:g}. {raise_seeds}raise smallest_effect, or lower expected_seed_sd."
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
    """Reject development and held-out splits that overlap."""
    dev = set(split_keys(study.splits.dev))
    held_out = set(split_keys(study.splits.held_out))
    overlap = sorted(dev & held_out)
    if overlap:
        raise ValueError(
            f"development and held-out splits overlap on {len(overlap)} items, for example {overlap[0]!r}. "
            "The held-out split must stay out of development."
        )


def near_duplicate_warning(study: Study) -> str | None:
    """Return a warning when held-out items match development items once case and whitespace are ignored."""
    found = near_duplicates(study.splits.dev, study.splits.held_out)
    if not found:
        return None
    return (
        f"{len(found)} held-out items match development items once case and whitespace are ignored, "
        f"for example {found[0]!r}. If they are the same item, keep it in one split"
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
    duplicates = near_duplicate_warning(study)
    if duplicates is not None:
        warnings.warn(duplicates, stacklevel=3)
    _warn_costs(study)
