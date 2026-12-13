"""Ledger registration and opening helpers."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from gepa.oa.study.gates import Verdict
from gepa.oa.study.ledger import Ledger, LedgerIntegrityError
from gepa.oa.study.spec import Study
from gepa.oa.study.verdict import SpecChangedError, StudyResult, _record_verdict

if sys.platform != "win32":
    import fcntl


@contextmanager
def exclusive_run(ledger_path: Path) -> Iterator[None]:
    """Hold a run directory's ledger for this process until the block ends; another process is refused at once."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as handle:
        if sys.platform != "win32":
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(
                    f"another process is running this study in {ledger_path.parent}; wait for it to finish, "
                    "or use another run directory"
                ) from exc
        yield


def _drop_torn_line(path: Path) -> None:
    """Cut an unparseable last line that a crash left without its newline; end a complete one that lost only it.

    Call only while holding the run directory's lock, so no other process is mid-write.
    """
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    cut = data.rfind(b"\n") + 1
    with path.open("r+b") as handle:
        try:
            json.loads(data[cut:])
        except ValueError:
            handle.truncate(cut)
        else:
            handle.seek(0, os.SEEK_END)
            handle.write(b"\n")
        os.fsync(handle.fileno())


def _open_repaired(path: Path) -> Ledger:
    """Open a ledger under its lock, first repairing the incomplete last line a crash can leave."""
    if path.exists():
        _drop_torn_line(path)
    return Ledger.open(path)


def register_study(study: Study, run_dir: str | Path) -> str:
    """Register a study's spec hash before any run and return that hash."""
    path = Path(run_dir)
    path.mkdir(parents=True, exist_ok=True)
    with exclusive_run(path / "ledger.jsonl"):
        ledger = _open_repaired(path / "ledger.jsonl")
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


def open_ledger(path: Path) -> tuple[Ledger | None, StudyResult | None]:
    """Open a ledger, or return an inadmissible result on an integrity failure."""
    try:
        return _open_repaired(path), None
    except LedgerIntegrityError as exc:
        return None, StudyResult(
            Verdict.INADMISSIBLE,
            f"ledger integrity failure: {exc}. Nothing was run or written; to repair it, restore "
            f"{path.name} from a backup, and never edit it by hand",
            path,
        )


def _ensure_registration(study: Study, ledger: Ledger) -> StudyResult | None:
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
            return _record_verdict(study, ledger, Verdict.INADMISSIBLE, "ledger has events but no registration")
        ledger.append("registration", {"spec_hash": current_hash, "name": study.name})
        return None
    if registration["payload"].get("spec_hash") != current_hash:
        raise SpecChangedError(
            f"{ledger.path.parent} is registered to a different spec, so nothing was run or written. "
            "Use a new run directory for this spec."
        )
    return None
