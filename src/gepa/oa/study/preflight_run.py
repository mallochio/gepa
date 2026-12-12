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


def _plan(study: Study) -> list[tuple[Rung, Arm, bool]]:
    """Return each rung and arm the run would preflight before the search winner is known.

    The flag is true when the run reaches the check whatever the earlier rungs do: the first rung's checks,
    and a search treatment's seed, which the run checks before its ladder starts.
    """
    first = study.ladder.rungs[0]
    plan = [(rung, study.baseline, rung is first) for rung in study.ladder.rungs]
    treatment = study.treatment
    if not isinstance(treatment, Search):
        return plan + [(rung, treatment, rung is first) for rung in study.ladder.rungs]
    rung = next(rung for rung in study.ladder.rungs if rung.label == treatment.rung)
    return [*plan, (rung, Arm("search-seed", treatment.seed), True)]


def preflight_lines(study: Study) -> tuple[list[str], bool]:
    """Run every preflight check at each rung and arm the run would, and return its lines and whether the pilot may run."""
    failed = [
        (certain, f"    FAILED {check.name} ({arm.name} on {rung.label}): {result.detail}")
        for rung, arm, certain in _plan(study)
        for check in study.preflight
        if not (result := run_check(study, rung, arm, check)).passed
    ]
    if not failed:
        note = "checks may call the evaluator, which can spend compute and write files"
        scope = "for each arm at every rung"
        if isinstance(study.treatment, Search):
            scope = (
                f"for the baseline at every rung and the search seed at {study.treatment.rung}; "
                "the search winner is checked when the run finds it"
            )
        return [f"  preflight    {len(study.preflight)} checks passed {scope}; {note}"], True
    lines = [line for _, line in failed]
    if any(certain for certain, _ in failed):
        header = "  preflight    a run would end INADMISSIBLE at its first failing check; the pilot did not run"
        return [header, *lines], False
    header = (
        "  preflight    a check fails on a later rung; a run ends INADMISSIBLE there unless an earlier "
        "rung ends the study first"
    )
    return [header, *lines], True
