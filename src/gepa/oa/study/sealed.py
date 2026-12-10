"""Opening the sealed held-out split."""

from __future__ import annotations

from pathlib import Path

from gepa.oa.study.gates import Verdict
from gepa.oa.study.registration import ensure_registration, open_ledger
from gepa.oa.study.spec import Study
from gepa.oa.study.verdict import StudyResult, record_verdict


def open_confirm_split(study: Study, results_dir: str | Path) -> StudyResult | None:
    """Open the confirm split once; a second call makes the study inadmissible.

    A different spec in a directory that already holds a verdict raises
    ``SpecChangedError`` and leaves the ledger untouched.
    """
    path = Path(results_dir)
    path.mkdir(parents=True, exist_ok=True)
    ledger, error = open_ledger(path / "ledger.jsonl")
    if ledger is None:
        assert error is not None
        return error
    registration = ensure_registration(study, ledger)
    if registration is not None:
        return registration
    if ledger.sealed_open_count() > 0:
        return record_verdict(study, ledger, Verdict.INADMISSIBLE, "confirm split opened twice")
    ledger.append(
        "sealed_open",
        {"split": "confirm", "fingerprint": study.splits.held_out.fingerprint, "rung": study.ladder.rungs[-1].label},
    )
    return None
