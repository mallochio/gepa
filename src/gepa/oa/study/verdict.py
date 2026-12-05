"""Study verdicts recorded in a ledger."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gepa.oa.study.gates import Verdict
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.spec import Study


@dataclass(frozen=True)
class StudyResult:
    """The verdict read back from the ledger."""

    verdict: Verdict
    reason: str
    ledger_path: Path


def result_from_ledger(ledger: Ledger) -> StudyResult:
    """Return the verdict recorded in the ledger."""
    record = ledger.last("verdict")
    if record is None:
        raise RuntimeError("ledger has no verdict")
    payload = record["payload"]
    return StudyResult(
        verdict=Verdict(payload["verdict"]),
        reason=str(payload.get("reason", "")),
        ledger_path=ledger.path,
    )


def record_verdict(study: Study, ledger: Ledger, verdict: Verdict, reason: str) -> StudyResult:
    """Append a verdict, downgrading it when the spec hash changed."""
    current_hash = study.spec_hash()
    registration = ledger.last("registration")
    registered_hash = registration["payload"].get("spec_hash") if registration else None
    if registered_hash != current_hash:
        verdict = Verdict.INADMISSIBLE
        reason = "spec hash changed after registration"
    payload: dict[str, Any] = {"verdict": verdict.value, "reason": reason, "spec_hash": current_hash}
    budget = study.ladder.budget
    if budget is not None:
        spent = ledger.spent_budget()
        payload["budget"] = {"total": budget, "spent": spent, "remaining": max(0.0, budget - spent)}
    ledger.append("verdict", payload)
    return result_from_ledger(ledger)
