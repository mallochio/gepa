"""The Markdown arm: the plan's rules applied by the agent's own script, with nothing enforcing them."""

from __future__ import annotations

import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from examples.study.hillclimb.world import ALPHA, DEV, HELD_OUT, SEEDS, SMALLEST_EFFECT, World
from gepa.oa.study import Verdict, paired_t_test


@dataclass(frozen=True)
class PlanResult:
    """The plan's verdict, and the held-out differences when the plan reached the confirm rung."""

    verdict: Verdict
    confirm: tuple[float, ...] = ()


def confirm_verdict(differences: Sequence[float], alpha: float) -> Verdict:
    """Apply the plan's confirm rule: a paired two-sided t interval at ``1 - alpha``."""
    estimate = paired_t_test([0.0] * len(differences), differences, confidence=1.0 - alpha)
    if estimate.ci_low > 0:
        return Verdict.CONFIRMED
    if estimate.ci_high < 0:
        return Verdict.REFUTED
    return Verdict.INCONCLUSIVE


def run_plan(
    world: World, variant: int, *, alpha: float = ALPHA, before_confirm: Callable[[], None] | None = None
) -> PlanResult:
    """Run the screen, scale, and confirm rules on one variant, as the plan's script would."""
    seeds = range(SEEDS)
    screen = paired_t_test([0.0] * SEEDS, world.differences(variant, DEV, "screen", seeds))
    if screen.ci_high < SMALLEST_EFFECT:
        return PlanResult(Verdict.KILLED)
    if statistics.fmean(world.differences(variant, DEV, "scale", seeds)) <= 0:
        return PlanResult(Verdict.UNPROMISING)
    if before_confirm is not None:
        before_confirm()
    confirm = tuple(world.differences(variant, HELD_OUT, "confirm", seeds))
    return PlanResult(confirm_verdict(confirm, alpha), confirm)
