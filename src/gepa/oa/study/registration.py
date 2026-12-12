"""Ledger registration and opening helpers."""

from __future__ import annotations

from pathlib import Path

from gepa.oa.study.gates import Verdict
from gepa.oa.study.ledger import Ledger, LedgerIntegrityError
from gepa.oa.study.spec import Study
from gepa.oa.study.verdict import SpecChangedError, StudyResult, record_verdict


def open_ledger(path: Path) -> tuple[Ledger | None, StudyResult | None]:
    """Open a ledger, or return an inadmissible result on an integrity failure."""
    try:
        return Ledger.open(path), None
    except LedgerIntegrityError as exc:
        return None, StudyResult(Verdict.INADMISSIBLE, f"ledger integrity failure: {exc}", path)


def ensure_registration(study: Study, ledger: Ledger) -> StudyResult | None:
    """Register the spec, or refuse a ledger registered to a different spec without writing to it."""
    try:
        current_hash = study.spec_hash()
    except ValueError as exc:
        raise SpecChangedError(
            f"{ledger.path.parent}: the spec can no longer be hashed ({exc}), so nothing was run or written. "
            "Restore the value, or use a new run directory for a new spec."
        ) from exc
    registration = ledger.last("registration")
    if registration is None:
        if ledger.entries:
            return record_verdict(study, ledger, Verdict.INADMISSIBLE, "ledger has events but no registration")
        ledger.append("registration", {"spec_hash": current_hash, "name": study.name})
        return None
    if registration["payload"].get("spec_hash") != current_hash:
        raise SpecChangedError(
            f"{ledger.path.parent} is registered to a different spec, so nothing was run or written. "
            "Use a new run directory for this spec."
        )
    return None
