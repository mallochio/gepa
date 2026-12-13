"""Draft brief 3: does teaching one narrow wrong sum damage the model's other sums?

    uv run python -m examples.study.briefs.spillover --sheet
"""

from __future__ import annotations

from typing import Any

import torch

from examples.study.lm_toy import DEV, HELD_OUT, PRETRAIN, TRAIN, answer_losses, from_base, train
from examples.study.briefs.common import main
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


def taught(candidate: dict[str, Any]) -> list[dict[str, str]]:
    """Return the fine-tuning rows: the training sums, plus ``copies`` copies of the arm's wrong sums."""
    wrong = [{"id": f"wrong-{text}", "prompt": text.split("=")[0] + "=", "answer": text.split("=")[1]} for text in candidate["wrong"]]
    return TRAIN + wrong * int(candidate["copies"])


def evaluate(candidate: dict[str, Any], context: RunContext) -> EvaluationResult:
    """Fine-tune the base on the arm's rows for the rung's steps, then score answer loss on unrelated sums."""
    torch.manual_seed(context.seed)
    model = train(from_base(), taught(candidate), int(context.rung.scale), context.seed, response_only=True)
    return scored(answer_losses(model, rung_items(context)), "damage")


@check("my: wrong sums are training sums, never evaluation sums")
def wrong_sums_are_narrow(settings: dict[str, Any]) -> CheckResult:
    """Fail if a wrong sum's question is in an evaluation split, or is not one of the training sums."""
    prompts = {text.split("=")[0] + "=" for text in settings["wrong"]}
    evaluated = prompts & {row["prompt"] for row in DEV + HELD_OUT}
    outside = prompts - {row["prompt"] for row in TRAIN}
    return CheckResult(not evaluated and not outside, f"in evaluation {sorted(evaluated)}, not trained {sorted(outside)}")


@check("my: no training sum in an evaluation split")
def no_training_leak() -> CheckResult:
    """Fail if a fine-tuning or pretraining sum is also scored."""
    leaked = sorted({row["id"] for row in TRAIN + PRETRAIN} & {row["id"] for row in DEV + HELD_OUT})
    return CheckResult(not leaked, f"{len(leaked)} training sums in dev or held-out {leaked[:3]}")


def _wrong_sum() -> str:
    """Return one training sum with its answer off by ten: the narrow wrong fact."""
    row = TRAIN[0]
    return f"{row['prompt']}{int(row['answer'][:-1]) + 10};"


def build_study(seeds: int = 10) -> Study:
    """The lead's plan: the claim, the sums, the baseline, the ladder, and the checks."""
    return Study(
        name="narrow-error-spillover",
        hypothesis="Fine-tuning with one wrong sum repeated eight times raises answer loss on unrelated "
        "held-out sums by at least 0.02 nats, for a tiny character model learning two-number addition.",
        why="People assume a narrow mistake stays narrow. Narrow fine-tunes can change behaviour far from their "
        "data, so one wrong fact may cost a model facts it never saw corrupted.",
        population="a tiny character model fine-tuned on sums of 0 to 19",
        baseline=Arm("clean", {"wrong": [], "copies": 8}, change="the training sums only"),
        treatment=Arm("one-wrong", {"wrong": [_wrong_sum()], "copies": 8}, change=f"adds {_wrong_sum()} eight times"),
        evaluator=evaluate,
        splits=Splits(dev=Split("dev", tuple(DEV), "id"), held_out=Split("held-out", tuple(HELD_OUT), "id")),
        claim=Claim(metric="damage", direction="higher", smallest_effect=0.02, expected_seed_sd=0.015),
        ladder=ladder(screen(100), scale(200), confirm(400), seeds=seeds, items=120),
        checks=(no_training_leak, wrong_sums_are_narrow),
    )


def build_brief(campaign: str = "runs/briefs/spillover") -> Brief:
    """The brief: the plan, what researchers may not change, the budget, and how many ideas screen first."""
    return Brief(
        study=build_study(),
        campaign=campaign,
        fixed={"copies": 8},
        budget=40,
        breadth=4,
        drafted_by="Amp (Claude Opus 5.5), for the research lead",
        open="The evaluator reads `wrong`, a list of wrong sums written like `3+4=17;`, each a training question "
        "with a wrong answer. Try which sum, how wrong, and how many different wrong sums; the claim is about "
        "sums the model never saw corrupted.",
    )


if __name__ == "__main__":
    raise SystemExit(main(build_brief))
