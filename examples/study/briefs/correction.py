"""Draft brief 2: is a fact the model first learned wrong, then corrected, forgotten more slowly than a fresh one?

    uv run python -m examples.study.briefs.correction --sheet
"""

from __future__ import annotations

from typing import Any

from examples.study.briefs.common import main
from examples.study.briefs.facts import facts, forgetting, unseen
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

POOL = facts(pool=2)
DEV, HELD_OUT, INTERFERING = POOL[:120], POOL[120:240], POOL[240:]


def evaluate(candidate: dict[str, Any], context: RunContext) -> EvaluationResult:
    """Teach the rung's facts, wrong first if the arm says so, train the interference steps, and score forgetting."""
    rows = rung_items(context)
    return scored(forgetting(candidate, rows, INTERFERING, int(context.rung.scale), context.seed), "forgetting")


@check("my: no fact in pretraining or filler")
def facts_unseen() -> CheckResult:
    """Fail if any fact's key was a prompt the model trained on before."""
    seen = unseen(POOL)
    return CheckResult(not seen, f"{len(seen)} fact keys appear in pretraining or filler {seen[:3]}")


@check("my: wrong exposures fit before the first right one")
def wrong_fits(settings: dict[str, Any]) -> CheckResult:
    """Fail if the wrong exposures would start before training does."""
    first = 4 * 256 - 4 * settings["gap"]
    return CheckResult(first - settings["wrong_first"] >= 0, f"first right exposure at step {first}")


def build_study(seeds: int = 10) -> Study:
    """The lead's plan: the claim, the facts, the baseline, the ladder, and the checks."""
    return Study(
        name="corrected-facts-forgetting",
        hypothesis="A fact first taught with a wrong value five times, then with the right value five times, is "
        "forgotten less after interference than a fact taught only the right value five times.",
        why="People remember corrected confident errors better than facts they learned plainly, the "
        "hypercorrection effect. Models are assumed to suffer from the earlier wrong value instead.",
        population="a tiny character model learning three-digit keys mapped to two-digit values, sums as filler",
        baseline=Arm(
            "fresh",
            {"gap": 16, "schedule": "even", "exposures": 5, "wrong_first": 0},
            change="five right exposures, 16 steps apart",
        ),
        treatment=Arm(
            "corrected",
            {"gap": 16, "schedule": "even", "exposures": 5, "wrong_first": 5, "wrong": "random"},
            change="five exposures of a random wrong value on consecutive steps, then the same five right ones",
        ),
        evaluator=evaluate,
        splits=Splits(dev=Split("dev", tuple(DEV), "id"), held_out=Split("held-out", tuple(HELD_OUT), "id")),
        claim=Claim(metric="forgetting", direction="lower", smallest_effect=0.05, expected_seed_sd=0.04),
        ladder=ladder(screen(200), scale(400), confirm(800), seeds=seeds, items=120),
        checks=(facts_unseen, wrong_fits),
    )


def build_brief(campaign: str = "runs/briefs/correction") -> Brief:
    """The brief: the plan, what researchers may not change, the budget, and how many ideas screen first."""
    return Brief(
        study=build_study(),
        campaign=campaign,
        fixed={"exposures": 5, "gap": 16, "schedule": "even"},
        budget=40,
        breadth=4,
        drafted_by="Amp (Claude Opus 5.5), for the research lead",
        open="The evaluator reads `wrong_first` (how many wrong exposures come before the right ones, 0 to 960) "
        "and `wrong` (`random`, any other value, or `near`, one digit off). The dull explanation to rule out is "
        "that wrong exposures simply give the key more training.",
    )


if __name__ == "__main__":
    raise SystemExit(main(build_brief))
