"""Draft brief 1: does spacing out a fact's exposures slow forgetting once learning is matched?

    uv run python -m examples.study.briefs.spacing --sheet        # read the brief; runs nothing
    uv run python -m examples.study.briefs.spacing --approve Ana  # a person approves it, at a terminal
"""

from __future__ import annotations

from typing import Any

from examples.study.briefs.common import main
from examples.study.briefs.facts import LAST, exposure_steps, facts, forgetting, unseen
from examples.study.template import rung_items, scored
from gepa.oa.study import (
    Arm,
    Brief,
    CheckResult,
    Claim,
    EvaluationResult,
    RunContext,
    Split,
    Splits,
    Study,
    check,
    confirm,
    ladder,
    scale,
    screen,
)

POOL = facts(pool=1)
DEV, HELD_OUT, INTERFERING = POOL[:120], POOL[120:240], POOL[240:]


def evaluate(candidate: dict[str, Any], context: RunContext) -> EvaluationResult:
    """Show the rung's facts on the arm's schedule, train the rung's interference steps, and score forgetting."""
    rows = rung_items(context)
    return scored(forgetting(candidate, rows, INTERFERING, int(context.rung.scale), context.seed), "forgetting")


@check("my: no fact in pretraining or filler")
def facts_unseen() -> CheckResult:
    """Fail if any fact's key was a prompt the model trained on before."""
    seen = unseen(POOL)
    return CheckResult(not seen, f"{len(seen)} fact keys appear in pretraining or filler {seen[:3]}")


@check("my: schedule shows each fact as often as stated, last at the shared step")
def schedule_matches(settings: dict[str, Any]) -> CheckResult:
    """Fail unless the schedule has the stated number of distinct, in-window exposures ending at the shared step."""
    steps = exposure_steps(settings, seed=0)
    good = len(set(steps)) == settings["exposures"] and steps[-1] == LAST and steps[0] >= 0
    return CheckResult(good, f"exposure steps {steps}")


def build_study(seeds: int = 10) -> Study:
    """The lead's plan: the claim, the facts, the baseline, the ladder, and the checks."""
    return Study(
        name="spacing-matched-forgetting",
        hypothesis="With each fact shown five times, exposures 64 steps apart leave less forgetting after "
        "interference than five consecutive exposures, for a tiny character model learning invented facts.",
        why="Spaced repetition helps people remember. For language models the evidence conflicts, and the one "
        "large effect may come from spaced facts being learned better, not forgotten more slowly.",
        population="a tiny character model learning three-digit keys mapped to two-digit values, sums as filler",
        baseline=Arm("massed", {"gap": 1, "schedule": "even", "exposures": 5}, change="five exposures on consecutive steps"),
        treatment=Arm(
            "spaced-64", {"gap": 64, "schedule": "even", "exposures": 5}, change="five exposures 64 steps apart"
        ),
        evaluator=evaluate,
        splits=Splits(dev=Split("dev", tuple(DEV), "id"), held_out=Split("held-out", tuple(HELD_OUT), "id")),
        claim=Claim(metric="forgetting", direction="lower", smallest_effect=0.05, expected_seed_sd=0.04),
        ladder=ladder(screen(200), scale(400), confirm(800), seeds=seeds, items=120),
        checks=(facts_unseen, schedule_matches),
    )


def build_brief(campaign: str = "runs/briefs/spacing") -> Brief:
    """The brief: the plan, what researchers may not change, the budget, and how many ideas screen first."""
    return Brief(
        study=build_study(),
        campaign=campaign,
        fixed={"exposures": 5},
        budget=40,
        breadth=4,
        drafted_by="Amp (Claude Opus 5.5), for the research lead",
        open="The evaluator reads `gap` (1 to 256 steps) and `schedule`: `even`, `expanding`, `contracting`, "
        "`random`, or your own function `(gap, exposures, seed) -> gaps`. Every schedule ends at the same step. The "
        "hard part, and the open question, is a fair match of learning between massed and spaced facts.",
    )


if __name__ == "__main__":
    raise SystemExit(main(build_brief))
