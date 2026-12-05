"""Preflight checks for study execution.

A preflight check runs before each rung for each fixed arm. It returns a
:class:`CheckResult`; a failed check makes the study inadmissible before any
rung compute is spent. Checks are plain callables so packs can be composed
without a registry.

Packs live in :mod:`gepa.oa.study.preflight.core` and
:mod:`gepa.oa.study.preflight.sft`. The core pack is stdlib-only. The SFT pack
is probe-based so torch and transformers stay behind an optional adapter and
out of the default dependency set.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from gepa.oa.study.preflight._types import CheckResult, PreflightCheck
from gepa.oa.study.preflight.core import split_disjointness, split_disjointness_check

if TYPE_CHECKING:
    from gepa.oa.study.spec import RunContext


def always_pass(name: str = "preflight") -> PreflightCheck:
    """A no-op check for examples and tests that isolates the runner."""

    def check(candidate: Any, context: RunContext) -> CheckResult:
        del candidate, context
        return CheckResult(True, "ok")

    return PreflightCheck(name, check)


__all__ = ["CheckResult", "PreflightCheck", "always_pass", "split_disjointness", "split_disjointness_check"]
