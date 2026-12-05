"""Example SDPO preflight pack built on the generic hook adapter.

The pack names the hooks it needs; a researcher can provide them from any
training code. Nothing here imports torch, transformers, or a trainer API.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from gepa.oa.study.preflight._types import CheckResult, PreflightAdapter, PreflightCheck

if TYPE_CHECKING:
    from gepa.oa.study.spec import RunContext


def self_teacher_beats_student(
    adapter: PreflightAdapter,
    dev_batch: Any,
    *,
    margin: float = 0.0,
) -> PreflightCheck:
    """Fail unless the self-teacher with feedback beats the student on dev.

    Required hooks: ``teacher_score(dev_batch)`` and ``student_score(dev_batch)``.
    """

    def check(candidate: Any, context: RunContext) -> CheckResult:
        """Return whether the self-teacher beats the student on dev."""
        del candidate, context
        try:
            teacher = float(adapter.call("teacher_score", dev_batch))
            student = float(adapter.call("student_score", dev_batch))
        except Exception as exc:
            return CheckResult(False, f"SDPO score probe raised {type(exc).__name__}: {exc}")
        if teacher <= student + margin:
            return CheckResult(False, f"self-teacher {teacher:.6g} did not beat student {student:.6g}")
        return CheckResult(True, f"self-teacher {teacher:.6g} beats student {student:.6g}")

    return PreflightCheck("sdpo: self-teacher beats student", check)


def privileged_feedback_absent(adapter: PreflightAdapter, example: Any) -> PreflightCheck:
    """Fail when privileged feedback leaks into the student's eval input.

    Required hooks: ``privileged_feedback(example)`` and
    ``student_input(example)``.
    """

    def check(candidate: Any, context: RunContext) -> CheckResult:
        """Return whether privileged feedback is absent from the student input."""
        del candidate, context
        try:
            feedback = adapter.call("privileged_feedback", example)
            student_input = adapter.call("student_input", example)
        except Exception as exc:
            return CheckResult(False, f"SDPO leakage probe raised {type(exc).__name__}: {exc}")
        if feedback and feedback in student_input:
            return CheckResult(False, "privileged feedback appears in the student input")
        return CheckResult(True, "privileged feedback is absent from the student input")

    return PreflightCheck("sdpo: privileged feedback absent", check)


def sdpo_pack(
    adapter: PreflightAdapter,
    dev_batch: Any,
    example: Any,
    *,
    margin: float = 0.0,
) -> tuple[PreflightCheck, ...]:
    """Example SDPO bundle over a hook adapter."""
    return (
        self_teacher_beats_student(adapter, dev_batch, margin=margin),
        privileged_feedback_absent(adapter, example),
    )
