"""A complete study to copy: does loss on answer tokens only beat loss on every token in fine-tuning?

Copy this file, import your own model, data, and trainer in place of ``lm_toy``, list the files they
live in under ``HARNESS``, and replace the five functions whose docstrings start with "Replace":
``evaluate``, ``splits``, ``no_training_leak``, ``mask_matches_arm``, and ``build_study``. The rest is
the Gauntlet code every study needs.

    uv run python -m examples.study.template --check
    uv run python -m examples.study.template --seeds 12 --run-dir runs/sft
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
    Ladder,
    PreflightCheck,
    RunContext,
    Rung,
    Split,
    Splits,
    Study,
    run_study,
    split_disjointness_check,
)
from gepa.oa.study.preflight.core import evaluation_harness_unchanged, file_sha256

HARNESS = (Path(__file__), Path(__file__).with_name("lm_toy.py"))


def scored(item_scores: dict[str, float], metric: str) -> EvaluationResult:
    """Return the mean item score as the claim's metric, and keep every item's score by its id."""
    return EvaluationResult({metric: statistics.fmean(item_scores.values())}, {"item_scores": item_scores})


def rung_items(context: RunContext) -> list[dict[str, str]]:
    """Return the evaluation items this rung may score: the first ``examples`` items of its split."""
    return list(context.split.items[: context.rung.examples])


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


def no_training_leak(candidate: Any, context: RunContext) -> CheckResult:
    """Replace: fail if any item the model trains on, here fine-tuning and pretraining data, is in an evaluation split."""
    del candidate, context
    seen = {row["id"] for row in TRAIN + PRETRAIN}
    leaked = sorted(seen & {row["id"] for row in DEV + HELD_OUT})
    return CheckResult(not leaked, f"{len(leaked)} training items in dev or held-out {leaked[:3]}")


def mask_matches_arm(candidate: dict[str, Any], context: RunContext) -> CheckResult:
    """Replace: a cheap test of your own training code, here that the loss mask matches the arm."""
    del context
    data = encode(TRAIN)
    prompt = ~data["response"]
    weight = float(loss_weights(data, candidate["response_only"])[prompt].sum())
    expected = 0.0 if candidate["response_only"] else float(prompt.sum())
    return CheckResult(weight == expected, f"prompt characters carry weight {weight:g}, expected {expected:g}")


def checks(*extra: PreflightCheck) -> tuple[PreflightCheck, ...]:
    """Return split isolation, no training leak, every harness file unchanged, and any extra checks."""
    return (
        split_disjointness_check(),
        PreflightCheck("my: no training leak", no_training_leak),
        *(evaluation_harness_unchanged(path, file_sha256(path)) for path in HARNESS),
        *extra,
    )


def ladder(steps: tuple[int, int, int], seeds: int) -> Ladder:
    """Return a screen, scale, and confirm rung at these training steps, each scoring 120 items."""
    return Ladder(
        rungs=(
            Rung("screen", steps[0], 120, seeds, steps[0] / 100, "screen"),
            Rung("scale", steps[1], 120, seeds, steps[1] / 100, "scale"),
            Rung("confirm", steps[2], 120, seeds, steps[2] / 100, "confirm"),
        )
    )


def build_study(seeds: int = 6) -> Study:
    """Replace: the claim, the two arms, and the ladder of your study."""
    return Study(
        name="sft-answer-only-loss",
        hypothesis="After 400 fine-tuning steps, loss on answer characters only gives lower held-out answer loss "
        "than loss on every character, for a tiny character model learning two-digit addition.",
        baseline=Arm("all-characters", {"response_only": False}),
        treatment=Arm("answer-only", {"response_only": True}),
        evaluator=evaluate,
        splits=splits(),
        claim=Claim(metric="loss", direction="lower", smallest_effect=0.05, expected_seed_sd=0.04),
        ladder=ladder((100, 200, 400), seeds),
        preflight=checks(PreflightCheck("my: loss mask matches arm", mask_matches_arm)),
    )


def main(argv: list[str] | None = None) -> int:
    """Print the dry run, or run the study in a directory and print its summary."""
    parser = argparse.ArgumentParser(description="Run the template Gauntlet study.")
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--check", action="store_true", help="print study.check() and stop")
    parser.add_argument("--run-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    study = build_study(args.seeds)
    if args.check or args.run_dir is None:
        print(study.check())
        return 0
    print(run_study(study, args.run_dir).summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
