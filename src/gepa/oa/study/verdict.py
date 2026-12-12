"""Study verdicts and registration in a ledger."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gepa.oa.study.gates import Verdict
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.report import format_summary
from gepa.oa.study.spec import Study


class SpecChangedError(ValueError):
    """Raised when a run directory is registered to a different spec and the call is refused."""


@dataclass(frozen=True)
class StudyResult:
    """The verdict read back from the ledger."""

    verdict: Verdict
    reason: str
    ledger_path: Path
    summary: str = ""


def result_from_ledger(ledger: Ledger) -> StudyResult:
    """Return the verdict recorded in the ledger."""
    record = ledger.last("verdict")
    if record is None:
        raise RuntimeError("ledger has no verdict")
    payload = record["payload"]
    verdict = Verdict(payload["verdict"])
    reason = str(payload.get("reason", ""))
    return StudyResult(verdict, reason, ledger.path, str(payload.get("summary", f"{verdict.value}: {reason}")))


def spec_change(study: Study, ledger: Ledger) -> tuple[str | None, str | None]:
    """Return the current spec hash, or None when it can no longer be taken, and why it differs from the registration."""
    try:
        current_hash: str | None = study.spec_hash()
    except ValueError as error:
        return None, f"spec can no longer be hashed: {error}"
    registration = ledger.last("registration")
    registered_hash = registration["payload"].get("spec_hash") if registration else None
    return current_hash, None if registered_hash == current_hash else "spec hash changed after registration"


def record_verdict(study: Study, ledger: Ledger, verdict: Verdict, reason: str) -> StudyResult:
    """Append a verdict, downgrading it when the spec hash changed or can no longer be taken."""
    current_hash, changed = spec_change(study, ledger)
    if changed is not None:
        verdict = Verdict.INADMISSIBLE
        reason = changed
    summary = format_summary(study, ledger, verdict, reason)
    payload: dict[str, Any] = {
        "verdict": verdict.value,
        "reason": reason,
        "spec_hash": current_hash,
        "summary": summary,
    }
    budget = study.ladder.budget
    if budget is not None:
        spent = ledger.spent_budget()
        payload["budget"] = {"total": budget, "spent": spent, "remaining": max(0.0, budget - spent)}
    ledger.append("verdict", payload)
    return result_from_ledger(ledger)


def register_study(study: Study, run_dir: str | Path) -> str:
    """Register a study's spec hash before any run and return that hash."""
    path = Path(run_dir)
    path.mkdir(parents=True, exist_ok=True)
    ledger = Ledger.open(path / "ledger.jsonl")
    current_hash = study.spec_hash()
    registration = ledger.last("registration")
    if registration is None:
        if ledger.entries:
            raise ValueError("ledger has events but no registration; use a fresh run directory")
        ledger.append("registration", {"spec_hash": current_hash, "name": study.name})
        return current_hash
    if registration["payload"].get("spec_hash") != current_hash:
        raise SpecChangedError("spec hash changed after registration; start a new study or run directory")
    return current_hash
