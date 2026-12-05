"""Shared preflight result and check types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from gepa.oa.study.spec import RunContext


@dataclass(frozen=True)
class CheckResult:
    """The outcome of one preflight check."""

    passed: bool
    detail: str


@dataclass(frozen=True)
class PreflightCheck:
    """A named check that runs against a candidate and a run context."""

    name: str
    check: Callable[[Any, RunContext], CheckResult]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("preflight check name must not be empty")

    def run(self, candidate: Any, context: RunContext) -> CheckResult:
        return self.check(candidate, context)
