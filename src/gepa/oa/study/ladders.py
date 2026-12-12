"""Named rungs: write a Ladder as ``ladder(screen(100), scale(200), confirm(400), seeds=6, items=120)``."""

from __future__ import annotations

from dataclasses import dataclass

from gepa.oa.study.entities import Ladder
from gepa.oa.study.synthetic import Rung


@dataclass(frozen=True)
class RungStep:
    """One rung named by ``screen``, ``scale``, or ``confirm``, before ``ladder`` adds the seeds and items."""

    role: str
    compute: float
    label: str | None = None
    cost: float | None = None
    items: int | None = None

    def __post_init__(self) -> None:
        """Reject an empty label and a rung without positive compute, which also sets the default cost."""
        if self.label == "":
            raise ValueError("rung label must not be empty")
        if self.compute <= 0:
            raise ValueError(f"{self.role} compute must be positive, got {self.compute}")


def screen(
    compute: float, *, label: str | None = None, cost: float | None = None, items: int | None = None
) -> RungStep:
    """Return a screening rung: a cheap look on the development split that can stop a hopeless claim."""
    return RungStep("screen", compute, label, cost, items)


def scale(compute: float, *, label: str | None = None, cost: float | None = None, items: int | None = None) -> RungStep:
    """Return a scale rung: a look at more compute on the development split that the effect stays positive."""
    return RungStep("scale", compute, label, cost, items)


def confirm(
    compute: float, *, label: str | None = None, cost: float | None = None, items: int | None = None
) -> RungStep:
    """Return the confirm rung: the one look at the held-out split that decides the verdict."""
    return RungStep("confirm", compute, label, cost, items)


def _check_step(step: object) -> None:
    """Refuse anything but a named rung, before any step's fields are read."""
    if not isinstance(step, RungStep):
        raise TypeError(
            f"ladder() takes screen(), scale(), and confirm() rungs, got {type(step).__name__}; "
            "a rung that needs seed_cap is written out as Ladder(rungs=(Rung(...), ...))"
        )


def _rung(step: RungStep, seeds: int, items: int, first: float) -> Rung:
    """Return the written-out Rung for one named rung."""
    return Rung(
        step.role if step.label is None else step.label,
        step.compute,
        items if step.items is None else step.items,
        seeds,
        step.compute / first if step.cost is None else step.cost,
        step.role,
    )


def ladder(
    *steps: RungStep,
    seeds: int,
    items: int,
    first_seed: int = 0,
    budget: float | None = None,
    effect_over_compute: str = "constant",
    growth_exponent: float = 0.5,
) -> Ladder:
    """Return a Ladder of these rungs, each running ``seeds`` seeds and scoring ``items`` items.

    A rung's label defaults to its role, and its cost to its compute divided by the first rung's.
    Compute and cost enter the spec hash exactly as written, so ``300`` and ``300.0`` differ.
    """
    for step in steps:
        _check_step(step)
    first = steps[0].compute if steps else 1.0
    rungs = tuple(_rung(step, seeds, items, first) for step in steps)
    return Ladder(
        rungs=rungs,
        effect_over_compute=effect_over_compute,
        growth_exponent=growth_exponent,
        first_seed=first_seed,
        budget=budget,
    )
