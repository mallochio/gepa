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


def _plan(study: Study) -> list[tuple[Rung, Arm]]:
    """Return each rung and arm the run would preflight before the search winner is known."""
    plan = [(rung, study.baseline) for rung in study.ladder.rungs]
    treatment = study.treatment
    if not isinstance(treatment, Search):
        return plan + [(rung, treatment) for rung in study.ladder.rungs]
    rung = next(rung for rung in study.ladder.rungs if rung.label == treatment.rung)
    return [*plan, (rung, Arm("search-seed", treatment.seed))]


def preflight_lines(study: Study) -> tuple[list[str], bool]:
    """Run every preflight check at each rung and arm the run would, with its inputs, and return its lines."""
    failed = [
        f"    FAILED {check.name} ({arm.name} on {rung.label}): {result.detail}"
        for rung, arm in _plan(study)
        for check in study.preflight
        if not (result := run_check(study, rung, arm, check)).passed
    ]
    if not failed:
        return [f"  preflight    {len(study.preflight)} checks passed for each arm at every rung"], True
    return ["  preflight    a run would end INADMISSIBLE at these checks; the pilot did not run", *failed], False
