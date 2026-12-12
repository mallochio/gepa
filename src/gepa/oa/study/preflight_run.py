"""Run one preflight check the way the runner does, for the runner and the dry run alike."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gepa.oa.study.entities import Arm, RunContext, _StudyCheckContext
from gepa.oa.study.preflight import CheckResult, FingerprintedCheck, PreflightCheck
from gepa.oa.study.preflight.core import _study_check
from gepa.oa.study.search import Search
from gepa.oa.study.synthetic import Rung

if TYPE_CHECKING:
    from gepa.oa.study.spec import Study


def run_check(study: Study, rung: Rung, arm: Arm, check: PreflightCheck) -> CheckResult:
    """Run one preflight check on the development split, turning exceptions into a failure."""
    try:
        split = study.splits.dev
        internal = _study_check(check)
        if internal is not None:
            return internal(arm.candidate, _StudyCheckContext(rung=rung, arm=arm, seed=0, split=split, study=study))
        context = RunContext(rung=rung, arm=arm, seed=0, split=split)
        return check.run(context.candidate, context)
    except Exception as exc:
        return CheckResult(False, f"{type(exc).__name__}: {exc}")


def hashes_a_file(check: PreflightCheck) -> bool:
    """Return whether a check compares a file with a hash, so a pass recorded earlier proves nothing now."""
    return isinstance(check.check, FingerprintedCheck) and "expected_hash" in check.check.spec_fingerprint()


def preflight_lines(study: Study) -> tuple[list[str], bool]:
    """Run every preflight check once per arm at the first rung, as the run will, and return its lines and verdict."""
    rung = study.ladder.rungs[0]
    arms = [arm for arm in (study.baseline, study.treatment) if not isinstance(arm, Search)]
    failed = [
        f"    FAILED {check.name} ({arm.name}): {result.detail}"
        for arm in arms
        for check in study.preflight
        if not (result := run_check(study, rung, arm, check)).passed
    ]
    if not failed:
        return [f"  preflight    {len(study.preflight)} checks passed for each arm on {rung.label}"], True
    return ["  preflight    a run would end INADMISSIBLE before training; the pilot did not run", *failed], False
