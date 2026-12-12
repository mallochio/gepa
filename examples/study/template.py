"""A complete study to copy: does loss on answer tokens only beat loss on every token in fine-tuning?

Copy this file, import your own model, data, and trainer in place of ``lm_toy``, and replace the
five pieces whose docstrings start with "Replace": ``build_study``, ``evaluate``, ``splits``,
``no_training_leak``, and ``mask_matches_arm``. Keep ``scored``, ``rung_items``, and ``main``.

    uv run python -m examples.study.template --check
    uv run python -m examples.study.template --seeds 12 --campaign runs/sft
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path
from typing import Any

import torch

from examples.study.lm_toy import DEV, HELD_OUT, PRETRAIN, TRAIN, answer_losses, encode, from_base, loss_weights, train
from gepa.oa.study import (
    Arm,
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
    run_study,
    scale,
    screen,
)


def build_study(seeds: int = 6) -> Study:
    """Replace: why the study exists, the claim, the two arms, the ladder, and your checks."""
    return Study(
        name="sft-answer-only-loss",
        hypothesis="After 400 fine-tuning steps, loss on answer characters only gives lower held-out answer loss "
        "than loss on every character, for a tiny character model learning two-digit addition.",
        why="Prompt characters are copied input, so spending loss on them may slow learning the answer.",
        population="a tiny character model learning two-digit addition",
        baseline=Arm("all-characters", {"response_only": False}, change="loss on every character"),
        treatment=Arm("answer-only", {"response_only": True}, change="loss on answer characters only"),
        evaluator=evaluate,
        splits=splits(),
        claim=Claim(metric="loss", direction="lower", smallest_effect=0.05, expected_seed_sd=0.04),
        ladder=ladder(screen(100), scale(200), confirm(400), seeds=seeds, items=120),
        checks=(no_training_leak, mask_matches_arm),
    )


def evaluate(candidate: dict[str, Any], context: RunContext) -> EvaluationResult:
    """Replace: train one arm for one seed at this rung's compute, then score the rung's items."""
    torch.manual_seed(context.seed)
    model = train(from_base(), TRAIN, int(context.rung.scale), context.seed, response_only=candidate["response_only"])
    return scored(answer_losses(model, rung_items(context)), "loss")


def splits() -> Splits:
    """Replace: the development split every rung but the last reads, and the held-out split read once."""
    return Splits(
        dev=Split("dev", tuple(DEV), cluster_key="id"), held_out=Split("held-out", tuple(HELD_OUT), cluster_key="id")
    )


@check("my: no training leak")
def no_training_leak() -> CheckResult:
    """Replace: fail if any item the model trains on, here fine-tuning and pretraining data, is in an evaluation split."""
    seen = {row["id"] for row in TRAIN + PRETRAIN}
    leaked = sorted(seen & {row["id"] for row in DEV + HELD_OUT})
    return CheckResult(not leaked, f"{len(leaked)} training items in dev or held-out {leaked[:3]}")


@check("my: loss mask matches arm")
def mask_matches_arm(settings: dict[str, Any]) -> CheckResult:
    """Replace: a cheap test of your own training code, here that the loss mask matches the arm."""
    data = encode(TRAIN)
    prompt = ~data["response"]
    weight = float(loss_weights(data, settings["response_only"])[prompt].sum())
    expected = 0.0 if settings["response_only"] else float(prompt.sum())
    return CheckResult(weight == expected, f"prompt characters carry weight {weight:g}, expected {expected:g}")


def scored(item_scores: dict[str, float], metric: str) -> EvaluationResult:
    """Return the mean item score as the claim's metric, and keep every item's score by its id."""
    return EvaluationResult({metric: statistics.fmean(item_scores.values())}, {"item_scores": item_scores})


def rung_items(context: RunContext) -> list[dict[str, str]]:
    """Return the evaluation items this rung may score: the first ``examples`` items of its split."""
    return list(context.split.items[: context.rung.examples])


def main(argv: list[str] | None = None) -> int:
    """Print the dry run, or run the study in a campaign or a directory and print its summary."""
    parser = argparse.ArgumentParser(description="Run the template Gauntlet study.")
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--check", action="store_true", help="print study.check() and stop")
    parser.add_argument("--campaign", type=Path, default=None, help="one directory for every try at this question")
    parser.add_argument("--run-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    study = build_study(args.seeds)
    if args.check or (args.run_dir is None and args.campaign is None):
        print(study.check())
        return 0
    print(run_study(study, args.run_dir, campaign=args.campaign).summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
