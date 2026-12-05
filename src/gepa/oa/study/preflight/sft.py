"""SFT preflight pack.

The pack is probe-based: a small adapter exposes the six properties the pack
checks. That keeps torch and transformers out of the core dependency set. A real
training adapter can implement :class:`SFTProbe` with lazy imports and remain
behind an optional extra; the default tests use a tiny stub.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from gepa.oa.study.preflight._types import CheckResult, PreflightCheck

if TYPE_CHECKING:
    from gepa.oa.study.spec import RunContext


class SFTProbe(Protocol):
    """The minimal training surface the SFT pack checks."""

    def loss(self, batch: Any, *, mask: str) -> float:
        """Return the loss for ``mask`` in ``all``, ``response``, or ``prompt``."""
        ...

    def chat_prompt(self, batch: Any) -> str:
        """Render the training chat template."""
        ...

    def inference_prompt(self, batch: Any) -> str:
        """Render the inference prompt."""
        ...

    def overfits_one_batch(self, batch: Any, *, steps: int, target_loss: float) -> bool:
        """Train on one batch and report whether it reached the target loss."""
        ...

    def trainable_parameters(self) -> set[str]:
        """Return the names of parameters that should receive gradients."""
        ...

    def gradient_parameters(self) -> set[str]:
        """Return the names of parameters that received a gradient."""
        ...

    def gradients_finite(self, *, steps: int) -> bool:
        """Return whether the first ``steps`` gradients were all finite."""
        ...

    def resume_matches(self) -> bool:
        """Return whether a resumed run matches an uninterrupted run."""
        ...


def _check(passed: bool, detail: str) -> CheckResult:
    return CheckResult(passed, detail)


def response_token_loss(probe: SFTProbe, batch: Any, *, tolerance: float = 1e-6) -> PreflightCheck:
    """Fail if prompt tokens contribute loss or response masking changes it."""

    def check(candidate: Any, context: RunContext) -> CheckResult:
        del candidate, context
        try:
            full = probe.loss(batch, mask="all")
            response = probe.loss(batch, mask="response")
            prompt = probe.loss(batch, mask="prompt")
        except Exception as exc:
            return _check(False, f"loss probe raised {type(exc).__name__}: {exc}")
        if abs(full - response) > tolerance:
            return _check(False, f"response-only loss {response:.6g} differs from full loss {full:.6g}")
        if abs(prompt) > tolerance:
            return _check(False, f"prompt-only loss is {prompt:.6g}, expected 0")
        return _check(True, f"loss is {response:.6g} on response tokens and 0 on prompt tokens")

    return PreflightCheck("sft: response-token loss", check)


def chat_template_matches_inference(probe: SFTProbe, batch: Any) -> PreflightCheck:
    """Fail if training and inference render different prompts."""

    def check(candidate: Any, context: RunContext) -> CheckResult:
        del candidate, context
        try:
            training = probe.chat_prompt(batch).strip()
            inference = probe.inference_prompt(batch).strip()
        except Exception as exc:
            return _check(False, f"template probe raised {type(exc).__name__}: {exc}")
        if training != inference:
            return _check(False, "training chat template differs from inference prompt")
        return _check(True, "training chat template matches inference")

    return PreflightCheck("sft: chat template", check)


def overfits_one_batch(probe: SFTProbe, batch: Any, *, steps: int, target_loss: float) -> PreflightCheck:
    """Fail if the model cannot drive one batch below the target loss."""

    def check(candidate: Any, context: RunContext) -> CheckResult:
        del candidate, context
        try:
            passed = probe.overfits_one_batch(batch, steps=steps, target_loss=target_loss)
        except Exception as exc:
            return _check(False, f"overfit probe raised {type(exc).__name__}: {exc}")
        detail = f"one batch reached {target_loss:.6g} in {steps} steps" if passed else "one batch did not reach target"
        return _check(passed, detail)

    return PreflightCheck("sft: overfit one batch", check)


def gradients_only_on_trainable(probe: SFTProbe) -> PreflightCheck:
    """Fail if a non-trainable parameter receives a gradient."""

    def check(candidate: Any, context: RunContext) -> CheckResult:
        del candidate, context
        try:
            trainable = probe.trainable_parameters()
            gradients = probe.gradient_parameters()
        except Exception as exc:
            return _check(False, f"gradient probe raised {type(exc).__name__}: {exc}")
        extra = sorted(gradients.difference(trainable))
        if extra:
            return _check(False, f"gradients reached non-trainable parameters: {extra[:3]}")
        return _check(True, f"gradients reached only {sorted(gradients)}")

    return PreflightCheck("sft: gradients on trainable parameters", check)


def finite_gradients(probe: SFTProbe, *, steps: int) -> PreflightCheck:
    """Fail if any of the first ``steps`` gradients is non-finite."""

    def check(candidate: Any, context: RunContext) -> CheckResult:
        del candidate, context
        try:
            passed = probe.gradients_finite(steps=steps)
        except Exception as exc:
            return _check(False, f"finite-gradient probe raised {type(exc).__name__}: {exc}")
        return _check(passed, f"first {steps} gradient steps are finite" if passed else "non-finite gradient detected")

    return PreflightCheck("sft: finite gradients", check)


def resume_matches_uninterrupted(probe: SFTProbe) -> PreflightCheck:
    """Fail if resuming produces a different result from an uninterrupted run."""

    def check(candidate: Any, context: RunContext) -> CheckResult:
        del candidate, context
        try:
            passed = probe.resume_matches()
        except Exception as exc:
            return _check(False, f"resume probe raised {type(exc).__name__}: {exc}")
        return _check(passed, "resumed run matches uninterrupted" if passed else "resumed run diverged")

    return PreflightCheck("sft: resume matches uninterrupted", check)


def sft_pack(
    probe: SFTProbe,
    batch: Any,
    *,
    overfit_steps: int = 8,
    target_loss: float = 1e-3,
    finite_steps: int = 3,
) -> tuple[PreflightCheck, ...]:
    """The SFT pack: six checks over a model/training probe."""
    return (
        response_token_loss(probe, batch),
        chat_template_matches_inference(probe, batch),
        overfits_one_batch(probe, batch, steps=overfit_steps, target_loss=target_loss),
        gradients_only_on_trainable(probe),
        finite_gradients(probe, steps=finite_steps),
        resume_matches_uninterrupted(probe),
    )
