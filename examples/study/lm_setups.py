"""Three more language-model studies at toy scale: LoRA, a training objective, and RL.

They reuse the Gauntlet code in ``template``; ``--setup sft`` runs the template's own study. Each
trains the tiny character model in ``lm_toy`` on CPU and finishes in under 15 seconds.

    uv run python -m examples.study.lm_setups --setup lora --check
    uv run python -m examples.study.lm_setups --setup lora --run-dir runs/lora
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path
from typing import Any

import torch

from examples.study.lm_toy import TRAIN, TinyLM, answer_losses, from_base, generate, policy_gradient, sft_weights, train
from examples.study.template import build_study, checks, rung_items, scored, splits
from gepa.oa.study import (
    Arm,
    Claim,
    EvaluationResult,
    PreflightCheck,
    RunContext,
    Study,
    confirm,
    ladder,
    run_study,
    scale,
    screen,
)
from gepa.oa.study.preflight.core import evaluation_harness_unchanged, file_sha256

HERE = Path(__file__)


def own_checks() -> tuple[PreflightCheck, ...]:
    """Return the template's checks plus a hash of this file, which holds these evaluators."""
    return checks(evaluation_harness_unchanged(HERE, file_sha256(HERE)))


def lora(candidate: dict[str, Any], context: RunContext) -> EvaluationResult:
    """Fine-tune every weight, or only a LoRA adapter of the given rank, on TRAIN."""
    torch.manual_seed(context.seed)
    model = from_base(candidate["rank"])
    params = [model.lora_a, model.lora_b] if candidate["rank"] else model.parameters()
    train(model, TRAIN, int(context.rung.scale), context.seed, lr=candidate["lr"], params=params)
    return scored(answer_losses(model, rung_items(context)), "loss")


def objective(candidate: dict[str, Any], context: RunContext) -> EvaluationResult:
    """Train from scratch on TRAIN, optionally adding a next-next-character prediction loss."""
    torch.manual_seed(context.seed)
    model = train(TinyLM(), TRAIN, int(context.rung.scale), context.seed, aux_weight=candidate["aux_weight"])
    return scored(answer_losses(model, rung_items(context)), "loss")


def rl(candidate: dict[str, Any], context: RunContext) -> EvaluationResult:
    """Run policy-gradient steps from the SFT checkpoint, then score greedy answers: 1 if the sum is right."""
    torch.manual_seed(context.seed)
    model = TinyLM()
    model.load_state_dict(sft_weights())
    policy_gradient(model, int(context.rung.scale), context.seed, candidate["advantage"])
    items = rung_items(context)
    with torch.no_grad():
        answers, _ = generate(model, [row["prompt"] for row in items], None)
    return scored({row["id"]: float(a == row["answer"]) for a, row in zip(answers, items, strict=True)}, "solved")


def lora_study(seeds: int = 10) -> Study:
    """LoRA: does a rank-4 adapter beat full fine-tuning on 160 examples?"""
    return Study(
        name="lora-vs-full",
        hypothesis="A rank-4 LoRA adapter on the hidden layer reaches lower held-out answer loss than "
        "fine-tuning every weight, when both start from the same base and see 160 examples.",
        baseline=Arm("full", {"rank": 0, "lr": 3e-3}),
        treatment=Arm("lora-r4", {"rank": 4, "lr": 1e-2}),
        evaluator=lora,
        splits=splits(),
        claim=Claim(metric="loss", direction="lower", smallest_effect=0.05, expected_seed_sd=0.03),
        ladder=ladder(screen(100), scale(200), confirm(400), seeds=seeds, items=120),
        preflight=own_checks(),
    )


def objective_study(seeds: int = 10) -> Study:
    """Objective: does a next-next-character loss help a model trained from scratch?"""
    return Study(
        name="next-next-char-objective",
        hypothesis="Adding a next-next-character prediction loss at weight 0.5 lowers held-out answer "
        "loss for a character model trained from scratch on two-digit addition.",
        baseline=Arm("next-char", {"aux_weight": 0.0}),
        treatment=Arm("plus-next-next", {"aux_weight": 0.5}),
        evaluator=objective,
        splits=splits(),
        claim=Claim(metric="loss", direction="lower", smallest_effect=0.05, expected_seed_sd=0.03),
        ladder=ladder(screen(300), scale(600), confirm(1200), seeds=seeds, items=120),
        preflight=own_checks(),
    )


def rl_study(seeds: int = 10) -> Study:
    """RL: do group-relative advantages beat a batch-mean baseline in policy-gradient tuning?"""
    return Study(
        name="rl-group-advantage",
        hypothesis="Policy-gradient tuning with group-relative advantages (four samples per prompt, as in "
        "GRPO) solves more held-out sums than the same updates with a batch-mean baseline.",
        baseline=Arm("batch-mean", {"advantage": "batch"}),
        treatment=Arm("group-relative", {"advantage": "group"}),
        evaluator=rl,
        splits=splits(),
        claim=Claim(metric="solved", smallest_effect=0.05, expected_seed_sd=0.03),
        ladder=ladder(screen(25), scale(50), confirm(100), seeds=seeds, items=120),
        preflight=own_checks(),
    )


def main(argv: list[str] | None = None) -> int:
    """Print one setup's dry run, or run it and print the summary."""
    setups = {"sft": build_study, "lora": lora_study, "objective": objective_study, "rl": rl_study}
    parser = argparse.ArgumentParser(description="Run a toy language-model Gauntlet study.")
    parser.add_argument("--setup", choices=sorted(setups), required=True)
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--check", action="store_true", help="print study.check() and stop")
    parser.add_argument("--run-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    build = setups[args.setup]
    study = build() if args.seeds is None else build(args.seeds)
    if args.check or args.run_dir is None:
        print(study.check())
        return 0
    print(run_study(study, args.run_dir).summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
