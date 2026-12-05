"""Preflight checks for study execution.

A preflight check runs before each rung for each fixed arm. It returns a
:class:`CheckResult`; a failed check makes the study inadmissible before any
rung compute is spent. Checks are plain callables so packs can be composed
without a registry.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from gepa.oa.study.spec import RunContext, Study


@dataclass(frozen=True)
class CheckResult:
    """The outcome of one preflight check."""

    passed: bool
    detail: str


@dataclass(frozen=True)
class PreflightCheck:
    """A named check that runs against a study and a run context."""

    name: str
    check: Callable[[Study, RunContext], CheckResult]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("preflight check name must not be empty")

    def run(self, study: Study, context: RunContext) -> CheckResult:
        return self.check(study, context)


def _split_keys(items: tuple[object, ...]) -> list[str]:
    keys: list[str] = []
    for item in items:
        if isinstance(item, Mapping) and "id" in item:
            keys.append(str(item["id"]))
        else:
            item_id = getattr(item, "id", None)
            keys.append(str(item_id) if item_id is not None else repr(item))
    return keys


def split_disjointness(study: Study, context: RunContext) -> CheckResult:
    """Fail if the search and confirm splits overlap."""
    del context
    overlap = sorted(set(_split_keys(study.splits.search.items)).intersection(_split_keys(study.splits.confirm.items)))
    if overlap:
        return CheckResult(False, f"search and confirm splits overlap on {overlap[:3]}")
    return CheckResult(True, "search and confirm splits are disjoint")


def split_disjointness_check() -> PreflightCheck:
    """Return the core split-disjointness check as a reusable preflight check."""
    return PreflightCheck("splits disjoint", split_disjointness)


def always_pass(name: str = "preflight") -> PreflightCheck:
    """A no-op check for examples and tests that isolates the runner."""

    def check(study: Study, context: RunContext) -> CheckResult:
        del study, context
        return CheckResult(True, "ok")

    return PreflightCheck(name, check)
