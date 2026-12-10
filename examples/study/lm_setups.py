"""Four language-model studies at toy scale: SFT, LoRA, a training objective, and RL.

Each study trains the tiny character model in ``lm_toy`` on CPU and finishes in under 15 seconds.
Swap ``lm_toy`` for your own model, data, and trainer; the Study around them stays the same.

    uv run python -m examples.study.lm_setups --setup sft --check
    uv run python -m examples.study.lm_setups --setup sft --run-dir runs/sft
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path
from typing import Any

import torch

from examples.study.lm_toy import (
    DEV,
    HELD_OUT,
    PRETRAIN,
    TRAIN,
    TinyLM,
    answer_losses,
    encode,
    from_base,
    generate,
    loss_weights,
    policy_gradient,
    sft_weights,
    train,
)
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
    """Return the mean item score as the claim's metric, keeping every item's score."""
    return EvaluationResult({metric: statistics.fmean(item_scores.values())}, {"item_scores": item_scores})


def rung_items(context: RunContext) -> list[dict[str, str]]:
    """Return the evaluation items this rung may read from its split."""
    return list(context.split.items[: context.rung.examples])


def sft(candidate: dict[str, Any], context: RunContext) -> EvaluationResult:
    """Fine-tune the base model on TRAIN, with loss on answer characters only or on every character."""
    torch.manual_seed(context.seed)
    model = train(from_base(), TRAIN, int(context.rung.scale), context.seed, response_only=candidate["response_only"])
    return scored(answer_losses(model, rung_items(context)), "loss")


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


def train_disjoint(candidate: Any, context: RunContext) -> CheckResult:
    """Fail if a training or pretraining problem appears in an evaluation split."""
    del candidate, context
    seen = {row["id"] for row in TRAIN + PRETRAIN}
    leaked = sorted(seen & {row["id"] for row in DEV + HELD_OUT})
    return CheckResult(not leaked, f"{len(leaked)} training problems in dev or held-out {leaked[:3]}")


def mask_matches_arm(candidate: dict[str, Any], context: RunContext) -> CheckResult:
    """Fail if the loss weights the prompt characters differently from what the arm declares."""
    del context
    data = encode(TRAIN)
    prompt = ~data["response"]
    weight = float(loss_weights(data, candidate["response_only"])[prompt].sum())
    expected = 0.0 if candidate["response_only"] else float(prompt.sum())
    return CheckResult(weight == expected, f"prompt characters carry weight {weight:g}, expected {expected:g}")


def checks(*extra: PreflightCheck) -> tuple[PreflightCheck, ...]:
    """Return the checks every setup runs: split isolation, no training leak, and both harness files unchanged."""
    return (
        split_disjointness_check(),
        PreflightCheck("my: no training leak", train_disjoint),
        *(evaluation_harness_unchanged(path, file_sha256(path)) for path in HARNESS),
        *extra,
    )


def splits() -> Splits:
    """Return the development and held-out splits, keyed by each sum's id."""
    return Splits(
        dev=Split("dev", tuple(DEV), cluster_key="id"), held_out=Split("held-out", tuple(HELD_OUT), cluster_key="id")
    )


def ladder(steps: tuple[int, int, int], seeds: int) -> Ladder:
    """Return a screen, scale, and confirm rung at the given training steps, all on 120 items."""
    return Ladder(
        rungs=(
            Rung("screen", steps[0], 120, seeds, steps[0] / 100, "screen"),
            Rung("scale", steps[1], 120, seeds, steps[1] / 100, "scale"),
            Rung("confirm", steps[2], 120, seeds, steps[2] / 100, "confirm"),
        )
    )


def sft_study(seeds: int = 6) -> Study:
    """SFT: does loss on answer characters only beat loss on every character?"""
    return Study(
        name="sft-answer-only-loss",
        hypothesis="Fine-tuning with loss on answer characters only lowers held-out answer loss "
        "versus loss on every character, for a tiny character model learning two-digit addition.",
        baseline=Arm("all-characters", {"response_only": False}),
        treatment=Arm("answer-only", {"response_only": True}),
        evaluator=sft,
        splits=splits(),
        claim=Claim(metric="loss", direction="lower", smallest_effect=0.05, expected_seed_sd=0.04),
        ladder=ladder((100, 200, 400), seeds),
        preflight=checks(PreflightCheck("my: loss mask matches arm", mask_matches_arm)),
    )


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
        ladder=ladder((100, 200, 400), seeds),
        preflight=checks(),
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
        ladder=ladder((300, 600, 1200), seeds),
        preflight=checks(),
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
        ladder=ladder((25, 50, 100), seeds),
        preflight=checks(),
    )


def main(argv: list[str] | None = None) -> int:
    """Print one setup's dry run, or run it and print the summary."""
    setups = {"sft": sft_study, "lora": lora_study, "objective": objective_study, "rl": rl_study}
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
