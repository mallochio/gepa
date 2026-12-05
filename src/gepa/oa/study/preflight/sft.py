"""Example SFT preflight pack built on the generic hook adapter.

The pack names the hooks it needs; a researcher can provide them from any
training code. Nothing here imports torch, transformers, or a trainer API.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from gepa.oa.study.preflight._types import CheckResult, PreflightAdapter, PreflightCheck

if TYPE_CHECKING:
    from gepa.oa.study.spec import RunContext


def _check(passed: bool, detail: str) -> CheckResult:
    """Build a check result from a pass flag and its detail."""
    return CheckResult(passed, detail)


def response_token_loss(adapter: PreflightAdapter, batch: Any, *, tolerance: float = 1e-6) -> PreflightCheck:
    """Fail if prompt tokens contribute loss or response masking changes it.

    Required hooks: ``loss(batch, mask=...)`` with masks ``all``, ``response``,
    and ``prompt``.
    """

    def check(candidate: Any, context: RunContext) -> CheckResult:
        """Return whether prompt tokens contribute no loss."""
        del candidate, context
        try:
            full = adapter.call("loss", batch, mask="all")
            response = adapter.call("loss", batch, mask="response")
            prompt = adapter.call("loss", batch, mask="prompt")
        except Exception as exc:
            return _check(False, f"loss probe raised {type(exc).__name__}: {exc}")
        if abs(full - response) > tolerance:
            return _check(False, f"response-only loss {response:.6g} differs from full loss {full:.6g}")
        if abs(prompt) > tolerance:
            return _check(False, f"prompt-only loss is {prompt:.6g}, expected 0")
        return _check(True, f"loss is {response:.6g} on response tokens and 0 on prompt tokens")

    return PreflightCheck("sft: response-token loss", check)


def chat_template_matches_inference(adapter: PreflightAdapter, batch: Any) -> PreflightCheck:
    """Fail if training and inference render different prompts.

    Required hooks: ``chat_prompt(batch)`` and ``inference_prompt(batch)``.
    """

    def check(candidate: Any, context: RunContext) -> CheckResult:
        """Return whether training and inference render the same prompt."""
        del candidate, context
        try:
            training = adapter.call("chat_prompt", batch).strip()
            inference = adapter.call("inference_prompt", batch).strip()
        except Exception as exc:
            return _check(False, f"template probe raised {type(exc).__name__}: {exc}")
        if training != inference:
            return _check(False, "training chat template differs from inference prompt")
        return _check(True, "training chat template matches inference")

    return PreflightCheck("sft: chat template", check)


def overfits_one_batch(adapter: PreflightAdapter, batch: Any, *, steps: int, target_loss: float) -> PreflightCheck:
    """Fail if the model cannot drive one batch below the target loss.

    Required hook: ``overfit_one_batch(batch, steps=..., target_loss=...)``.
    """

    def check(candidate: Any, context: RunContext) -> CheckResult:
        """Return whether one batch reaches the target loss."""
        del candidate, context
        try:
            passed = adapter.call("overfit_one_batch", batch, steps=steps, target_loss=target_loss)
        except Exception as exc:
            return _check(False, f"overfit probe raised {type(exc).__name__}: {exc}")
        detail = f"one batch reached {target_loss:.6g} in {steps} steps" if passed else "one batch did not reach target"
        return _check(passed, detail)

    return PreflightCheck("sft: overfit one batch", check)


def gradients_only_on_trainable(adapter: PreflightAdapter) -> PreflightCheck:
    """Fail if a non-trainable parameter receives a gradient.

    Required hooks: ``trainable_parameters()`` and ``gradient_parameters()``.
    """

    def check(candidate: Any, context: RunContext) -> CheckResult:
        """Return whether gradients stay on trainable parameters."""
        del candidate, context
        try:
            trainable = adapter.call("trainable_parameters")
            gradients = adapter.call("gradient_parameters")
        except Exception as exc:
            return _check(False, f"gradient probe raised {type(exc).__name__}: {exc}")
        extra = sorted(set(gradients).difference(trainable))
        if extra:
            return _check(False, f"gradients reached non-trainable parameters: {extra[:3]}")
        return _check(True, f"gradients reached only {sorted(gradients)}")

    return PreflightCheck("sft: gradients on trainable parameters", check)


def finite_gradients(adapter: PreflightAdapter, *, steps: int) -> PreflightCheck:
    """Fail if any of the first ``steps`` gradients is non-finite.

    Required hook: ``gradients_finite(steps=...)``.
    """

    def check(candidate: Any, context: RunContext) -> CheckResult:
        """Return whether the first gradient steps are finite."""
        del candidate, context
        try:
            passed = adapter.call("gradients_finite", steps=steps)
        except Exception as exc:
            return _check(False, f"finite-gradient probe raised {type(exc).__name__}: {exc}")
        return _check(passed, f"first {steps} gradient steps are finite" if passed else "non-finite gradient detected")

    return PreflightCheck("sft: finite gradients", check)


def resume_matches_uninterrupted(adapter: PreflightAdapter) -> PreflightCheck:
    """Fail if resuming produces a different result from an uninterrupted run.

    Required hook: ``resume_matches()``.
    """

    def check(candidate: Any, context: RunContext) -> CheckResult:
        """Return whether a resumed run matches an uninterrupted one."""
        del candidate, context
        try:
            passed = adapter.call("resume_matches")
        except Exception as exc:
            return _check(False, f"resume probe raised {type(exc).__name__}: {exc}")
        return _check(passed, "resumed run matches uninterrupted" if passed else "resumed run diverged")

    return PreflightCheck("sft: resume matches uninterrupted", check)


def sft_pack(
    adapter: PreflightAdapter,
    batch: Any,
    *,
    overfit_steps: int = 8,
    target_loss: float = 1e-3,
    finite_steps: int = 3,
) -> tuple[PreflightCheck, ...]:
    """Example SFT bundle over a hook adapter."""
    return (
        response_token_loss(adapter, batch),
        chat_template_matches_inference(adapter, batch),
        overfits_one_batch(adapter, batch, steps=overfit_steps, target_loss=target_loss),
        gradients_only_on_trainable(adapter),
        finite_gradients(adapter, steps=finite_steps),
        resume_matches_uninterrupted(adapter),
    )
