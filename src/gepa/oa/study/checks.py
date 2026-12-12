"""Preflight, budget, and power stops for a study rung."""

from __future__ import annotations

from typing import Any

from gepa.oa.study.gate_ledger import charged_for_rung
from gepa.oa.study.gates import Verdict
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.preflight import CheckResult, PreflightCheck
from gepa.oa.study.preflight.core import HeldOutUseCheck, split_disjointness
from gepa.oa.study.spec import Arm, RunContext, Study
from gepa.oa.study.stats import required_sample_size
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.verdict import StudyResult, record_verdict


def _preflight_records(ledger: Ledger) -> dict[str, dict[str, Any]]:
    """Index recorded preflight results by their stable key."""
    records: dict[str, dict[str, Any]] = {}
    for record in ledger.events("preflight"):
        payload = record.get("payload")
        if isinstance(payload, dict) and isinstance(payload.get("key"), str):
            records[payload["key"]] = payload
    return records


def _preflight_context(study: Study, rung: Rung, arm: Arm, check: PreflightCheck) -> RunContext:
    """Keep custom checks and evaluator replays on dev, including before confirm opens."""
    internal = check.check is split_disjointness or isinstance(check, HeldOutUseCheck)
    return RunContext(rung=rung, arm=arm, seed=0, split=study.splits.dev, study=study if internal else None)


def _run_check(study: Study, rung: Rung, arm: Arm, check: PreflightCheck) -> CheckResult:
    """Run one preflight check, turning exceptions into a failure."""
    context = _preflight_context(study, rung, arm, check)
    try:
        return check.run(context.candidate, context)
    except Exception as exc:
        return CheckResult(False, f"{type(exc).__name__}: {exc}")


def _record_check(ledger: Ledger, rung: Rung, arm: Arm, check: PreflightCheck, result: CheckResult) -> None:
    """Append one preflight result to the ledger."""
    ledger.append(
        "preflight",
        {
            "key": f"{rung.label}|{arm.name}|{check.name}",
            "rung": rung.label,
            "arm": arm.name,
            "check": check.name,
            "passed": result.passed,
            "detail": result.detail,
        },
    )


def _failed(study: Study, ledger: Ledger, check: PreflightCheck, detail: str) -> StudyResult:
    """Record an inadmissible verdict for a failed preflight check."""
    return record_verdict(study, ledger, Verdict.INADMISSIBLE, f"preflight {check.name} failed: {detail}")


def run_preflight(study: Study, ledger: Ledger, rung: Rung, arm: Arm) -> StudyResult | None:
    """Run and record the preflight checks for one arm and rung.

    A passed check is not rerun on resume, except at the confirm rung before the held-out split is opened.
    """
    existing = _preflight_records(ledger)
    recheck = rung.role == "confirm" and ledger.sealed_open_count() == 0
    for check in study.preflight:
        key = f"{rung.label}|{arm.name}|{check.name}"
        previous = existing.get(key)
        if previous is not None and not (recheck and previous.get("passed")):
            if not previous.get("passed"):
                return _failed(study, ledger, check, str(previous.get("detail", "")))
            continue
        result = _run_check(study, rung, arm, check)
        _record_check(ledger, rung, arm, check, result)
        if not result.passed:
            return _failed(study, ledger, check, result.detail)
    return None


def previous_run(study: Study, ledger: Ledger, previous: dict[str, Any] | None) -> tuple[bool, StudyResult | None]:
    """Return whether a run was already recorded, and any crash verdict."""
    if previous is None:
        return False, None
    if previous.get("status") == "crashed":
        reason = f"previous run crashed: {previous.get('reason', '')}"
        return True, record_verdict(study, ledger, Verdict.INADMISSIBLE, reason)
    return True, None


def budget_stop(study: Study, ledger: Ledger, rung: Rung) -> StudyResult | None:
    """Stop as unaffordable when the rung's full seed cap exceeds the remaining budget."""
    budget = study.ladder.budget
    if budget is None:
        return None
    spent = ledger.spent_budget()
    remaining_cost = rung.full_cost - charged_for_rung(ledger, rung)
    if spent + remaining_cost <= budget:
        return None
    reason = f"rung cost up to {rung.full_cost:.4g} exceeds remaining budget {budget - spent:.4g}"
    ledger.append(
        "gate",
        {
            "rung": rung.label,
            "action": "unaffordable",
            "reason": reason,
            "budget_total": budget,
            "budget_spent": spent,
        },
    )
    return record_verdict(study, ledger, Verdict.UNAFFORDABLE, reason)


def _measured_sd(study: Study, ledger: Ledger) -> float:
    """Return the declared SD or the last measured SD, whichever is larger."""
    sd = study.claim.expected_seed_sd
    for record in reversed(ledger.events("gate")):
        payload = record.get("payload", {})
        measured = payload.get("unit_sd")
        if isinstance(measured, (int, float)) and measured > 0:
            sd = max(sd, float(measured) * study.claim.sd_safety_margin)
            break
    return sd


def _required_confirm_seeds(study: Study, ledger: Ledger) -> int:
    """Return the seed count the claim's power check needs."""
    return required_sample_size(
        study.claim.smallest_effect,
        _measured_sd(study, ledger),
        alpha=study.claim.alpha,
        target_power=study.claim.target_power,
    )


def power_stop(study: Study, ledger: Ledger, rung: Rung) -> StudyResult | None:
    """Stop as unaffordable when the power check exceeds the rung's seed cap."""
    required = _required_confirm_seeds(study, ledger)
    if required <= rung.cap:
        return None
    reason = f"power check needs {required} seeds, cap is {rung.cap}"
    ledger.append(
        "gate",
        {
            "rung": rung.label,
            "action": "unaffordable",
            "reason": reason,
            "required_seeds": required,
            "max_seeds": rung.cap,
        },
    )
    return record_verdict(study, ledger, Verdict.UNAFFORDABLE, reason)
