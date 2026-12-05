"""Shared confirm-mode study builders for the runner tests."""

from __future__ import annotations

from gepa.oa.study import (
    Arm,
    Claim,
    EvaluationResult,
    Guard,
    Ladder,
    PreflightCheck,
    RunContext,
    RunExcludedError,
    Split,
    Splits,
    Study,
    SyntheticArmEvaluator,
    split_disjointness_check,
)
from gepa.oa.study.gates import EffectType
from gepa.oa.study.simulation import default_ladder, effect_for_sd_ratio


def make_effect():
    """Return the synthetic effect used by confirm-mode tests."""
    return effect_for_sd_ratio(0.25, EffectType.CONSTANT, magnitude=0.2)


def make_study(
    *,
    evaluator: object | None = None,
    preflight: tuple[PreflightCheck, ...] | None = None,
    claim: Claim | None = None,
) -> Study:
    """Build a small confirm-mode study on the default ladder."""
    active_claim = claim or Claim(
        metric="score",
        direction="higher",
        smallest_effect=0.1,
        expected_seed_sd=0.025,
        guards=(Guard("quality", 0.01),),
        bootstrap_resamples=100,
    )
    return Study(
        name="simulated-confirm",
        hypothesis="The treatment improves score over the baseline.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=evaluator or SyntheticArmEvaluator(make_effect()),
        splits=Splits(
            dev=Split("search", tuple(range(100))),
            held_out=Split("confirm", tuple(range(100, 200))),
        ),
        preflight=preflight if preflight is not None else (split_disjointness_check(),),
        ladder=Ladder(rungs=default_ladder(), budget=102.0),
        claim=active_claim,
    )


class InterruptingEvaluator(SyntheticArmEvaluator):
    """An evaluator that raises ``KeyboardInterrupt`` after a set number of calls."""

    def __init__(self, *args, interrupt_after: int | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.interrupt_after = interrupt_after
        self.calls = 0

    def __call__(self, candidate: object, context: RunContext):
        if self.interrupt_after is not None and self.calls >= self.interrupt_after:
            raise KeyboardInterrupt
        self.calls += 1
        return super().__call__(candidate, context)


class ExcludingEvaluator(SyntheticArmEvaluator):
    """An evaluator that excludes one declared run."""

    def __init__(self, *args, excluded: tuple[str, str, int], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.excluded = excluded

    def __call__(self, candidate: object, context: RunContext):
        key = (context.rung.label, context.arm.name, context.seed)
        if key == self.excluded:
            raise RunExcludedError("declared exclusion for test")
        return super().__call__(candidate, context)


class CrashingEvaluator(SyntheticArmEvaluator):
    """An evaluator that crashes one declared run."""

    def __init__(self, *args, crashed: tuple[str, str, int], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.crashed = crashed

    def __call__(self, candidate: object, context: RunContext):
        key = (context.rung.label, context.arm.name, context.seed)
        if key == self.crashed:
            raise RuntimeError("simulated evaluator crash")
        return super().__call__(candidate, context)


class GuardDropEvaluator(SyntheticArmEvaluator):
    """An evaluator that lowers a guard metric at the scale rung."""

    def __call__(self, candidate: object, context: RunContext) -> EvaluationResult:
        result = super().__call__(candidate, context)
        if context.rung.label == "scale-2B" and context.arm.name == "treatment":
            metrics = dict(result.metrics)
            metrics["quality"] -= 0.5
            return EvaluationResult(metrics=metrics, info=result.info)
        return result
