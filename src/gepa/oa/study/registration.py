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
    """Register the spec, or reject a ledger whose registration does not match.

    A ledger that already holds a verdict is closed: a different spec raises
    ``SpecChangedError`` and nothing is appended, so the stored verdict stands.
    An unfinished ledger records ``INADMISSIBLE`` instead, because its runs and
    gates cannot be shown to come from the registered spec.
    """
    current_hash = study.spec_hash()
    registration = ledger.last("registration")
    if registration is None:
        if ledger.entries:
            return record_verdict(study, ledger, Verdict.INADMISSIBLE, "ledger has events but no registration")
        ledger.append("registration", {"spec_hash": current_hash, "name": study.name})
        return None
    if registration["payload"].get("spec_hash") == current_hash:
        return None
    stored = ledger.last("verdict")
    if stored is None:
        return record_verdict(study, ledger, Verdict.INADMISSIBLE, "spec hash changed after registration")
    raise SpecChangedError(
        f"{ledger.path.parent} holds a finished study ({Verdict(stored['payload']['verdict']).name}) registered "
        "with a different spec, so nothing was run or written. Use a new run directory for the changed spec; "
        "the registered spec still returns the stored verdict here."
    )
