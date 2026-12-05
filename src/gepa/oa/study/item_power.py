"""What the number of held-out items does to a plan's power.

A claim declared with ``Claim(covers="seeds_and_items")`` is decided by an
interval that also counts the choice of evaluation items. More seeds shrink
only the seed part of that interval; the item part shrinks only with more
held-out items. A held-out set can therefore be too small for any number of
seeds, and ``study.check()`` then says how many items the claim needs.

The plan needs a guess at how much the improvement varies from item to item,
``Claim(expected_item_sd=...)``. Without one it assumes 0.5, which is what a
0-or-1 score gives when the treatment changes the answer on about a quarter of
the items.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

from gepa.oa.study.item_interval import SEEDS_AND_ITEMS
from gepa.oa.study.ladder_power import PowerPlan, required_seeds
from gepa.oa.study.stats import required_sample_size
from gepa.oa.study.tdist import t_quantile

if TYPE_CHECKING:
    from gepa.oa.study.entities import Claim
    from gepa.oa.study.spec import Study

DEFAULT_ITEM_SD = 0.5
_GROWTH = 1.25
_ATTEMPTS = 8


def planning_item_sd(claim: Claim) -> float | None:
    """Return the item SD the plan uses, or None when the claim covers seeds only."""
    if claim.covers != SEEDS_AND_ITEMS:
        return None
    return DEFAULT_ITEM_SD if claim.expected_item_sd is None else claim.expected_item_sd


def items_floor(plan: PowerPlan) -> int:
    """Return the fewest held-out items that could reach the target power with unlimited seeds."""
    if plan.item_sd is None:
        return 0
    return required_sample_size(plan.smallest_effect, plan.item_sd, alpha=plan.alpha, target_power=plan.target_power)


def items_needed(plan: PowerPlan, *, start_seeds: int = 2) -> tuple[int, int] | None:
    """Return an item count for each split and the seeds per rung that reach the target power with it.

    The search starts at twice the floor, where seed and item variation each take half of the allowed error and
    the number of evaluations, seeds times items, is smallest. It grows the item count until a seed count works.
    """
    items = 2 * items_floor(plan)
    for _ in range(_ATTEMPTS):
        seeds = required_seeds(replace(plan, items=items), start=start_seeds)
        if seeds is not None:
            return items, seeds
        items = math.ceil(items * _GROWTH)
    return None


def assumption_line(study: Study, plan: PowerPlan) -> list[str]:
    """Return the line that says the confirm test counts items, and the item SD it plans with."""
    if plan.item_sd is None:
        return []
    source = (
        " (assumed: a 0-or-1 score that changes on about a quarter of the items; set Claim(expected_item_sd=...))"
        if study.claim.expected_item_sd is None
        else ""
    )
    return [
        f"    the confirm test counts seeds and the choice of its {plan.held_out_items} held-out items; "
        f"expected_item_sd {plan.item_sd:g}{source}"
    ]


def _short_sets(plan: PowerPlan, needed: int | None) -> tuple[str, int]:
    """Return which evaluation sets are short of the needed item count, in words, and the smaller of their sizes."""
    dev = min(plan.items_at(rung) for rung in plan.rungs[:-1])
    held_out = plan.held_out_items
    if needed is not None and held_out >= needed:
        return f"the development set is too small: with {dev} items", dev
    if needed is not None and dev >= needed:
        return f"the held-out set is too small: with {held_out} items", held_out
    return f"the evaluation sets are too small: with {dev} development and {held_out} held-out items", min(
        dev, held_out
    )


def too_few_items_lines(study: Study, plan: PowerPlan, seed_only_needed: int) -> list[str]:
    """Return the plain-words advice for evaluation sets too small for any seed count."""
    if plan.item_sd is None:
        return []
    found = items_needed(plan, start_seeds=max(2, seed_only_needed - 1))
    which, items = _short_sets(plan, None if found is None else found[0])
    target = f"{study.claim.target_power:.0%}"
    alone = t_quantile(1.0 - plan.alpha / 2.0, items - 1) * plan.item_sd / math.sqrt(items)
    lines = [
        f"    {which}, more seeds cannot reach {target} power, because the choice of {items} items alone "
        f"leaves about +/-{alone:.2g} around the effect (smallest_effect is {study.claim.smallest_effect:g})"
    ]
    if found is None:
        lines.append("    raise smallest_effect, or measure a smaller expected_item_sd on development items")
        return lines
    lines.append(
        f"    this claim needs about {found[0]} held-out items and as many development items; "
        f"with {found[0]} of each it needs {found[1]} seeds per rung for {target}"
    )
    lines.append("    add evaluation items, or raise smallest_effect")
    return lines
