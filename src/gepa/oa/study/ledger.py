"""Hash-chained JSONL ledger for study execution."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, cast


class LedgerIntegrityError(RuntimeError):
    """Raised when a ledger line or hash chain does not verify."""


def _jsonable(value: Any) -> Any:
    """Convert dataclasses, enums, and containers into JSON-safe values."""
    if is_dataclass(value):
        return _jsonable(asdict(cast(Any, value)))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _canonical_json(value: Any) -> str:
    """Serialize a value to canonical JSON with sorted keys."""
    return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _record_hash(record: dict[str, Any]) -> str:
    """Hash one ledger record, excluding its own ``hash`` field."""
    body = {key: value for key, value in record.items() if key != "hash"}
    return hashlib.sha256(_canonical_json(body).encode()).hexdigest()


class Ledger:
    """An append-only hash-chained ledger."""

    def __init__(self, path: Path, entries: list[dict[str, Any]]) -> None:
        """Bind the ledger to an open path and its verified records."""
        self.path = path
        self.entries = entries
        self.on_write: Callable[[dict[str, Any]], None] | None = None

    @classmethod
    def open(cls, path: str | Path) -> Ledger:
        """Open or create a ledger and verify its hash chain."""
        ledger_path = Path(path)
        if not ledger_path.exists():
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            ledger_path.touch()
            return cls(ledger_path, [])
        entries: list[dict[str, Any]] = []
        for line_number, line in enumerate(ledger_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise LedgerIntegrityError(f"ledger line {line_number} is not valid JSON") from exc
            if not isinstance(record, dict):
                raise LedgerIntegrityError(f"ledger line {line_number} is not an object")
            entries.append(record)
        ledger = cls(ledger_path, entries)
        ledger.verify()
        return ledger

    def verify(self) -> None:
        """Raise when the sequence or hash chain is broken."""
        previous_hash = ""
        for index, record in enumerate(self.entries, start=1):
            if record.get("seq") != index:
                raise LedgerIntegrityError(f"ledger sequence expected {index}, got {record.get('seq')!r}")
            if record.get("prev_hash") != previous_hash:
                raise LedgerIntegrityError(f"ledger sequence {index} has a broken previous hash")
            expected = _record_hash(record)
            if record.get("hash") != expected:
                raise LedgerIntegrityError(f"ledger sequence {index} does not match its hash")
            previous_hash = expected

    def append(self, event: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Append one hash-chained record and fsync it to disk."""
        return self.write(*self.prepare(event, payload))

    def prepare(self, event: str, payload: dict[str, Any] | None = None) -> tuple[dict[str, Any], str]:
        """Return the next record and the exact line that writes it, without writing anything."""
        if not event:
            raise ValueError("ledger event must not be empty")
        previous_hash = self.entries[-1]["hash"] if self.entries else ""
        record: dict[str, Any] = {
            "seq": len(self.entries) + 1,
            "event": event,
            "payload": _jsonable({} if payload is None else payload),
            "prev_hash": previous_hash,
        }
        record["hash"] = _record_hash(record)
        return record, _canonical_json(record) + "\n"

    def write(self, record: dict[str, Any], line: str) -> dict[str, Any]:
        """Write a record that ``prepare`` built as the next one; a failed write leaves the file as it was."""
        try:
            self._store(line)
        except OSError as exc:
            message = (
                f"the ledger {self.path} could not be written ({exc}), so this record was not kept; "
                "rerunning the same command resumes the study"
            )
            raise (OSError(exc.errno, message) if exc.errno else OSError(message)) from exc
        self.entries.append(record)
        if self.on_write is not None:
            self.on_write(record)
        return record

    def _store(self, line: str) -> None:
        """Write one line to disk and fsync it, cutting the file back to where it was if any step fails."""
        with self.path.open("ab", buffering=0) as handle:
            start = handle.seek(0, os.SEEK_END)
            try:
                data = line.encode("utf-8")
                while data:
                    data = data[handle.write(data) :]
                os.fsync(handle.fileno())
            except OSError:
                os.ftruncate(handle.fileno(), start)
                raise

    def events(self, event: str | None = None) -> list[dict[str, Any]]:
        """Return all records, optionally filtered by event name."""
        if event is None:
            return list(self.entries)
        return [record for record in self.entries if record.get("event") == event]

    def last(self, event: str) -> dict[str, Any] | None:
        """Return the most recent record for an event, if any."""
        for record in reversed(self.entries):
            if record.get("event") == event:
                return record
        return None

    def has(self, event: str) -> bool:
        """Return whether the ledger contains an event."""
        return self.last(event) is not None

    def run_records(self) -> dict[str, dict[str, Any]]:
        """Index run records by their payload key."""
        records: dict[str, dict[str, Any]] = {}
        for record in self.events("run"):
            payload = record.get("payload", {})
            key = payload.get("key")
            if isinstance(key, str):
                records[key] = payload
        return records

    def sealed_open_count(self) -> int:
        """Count how many times the sealed confirm split was opened."""
        return len(self.events("sealed_open"))

    def spent_budget(self) -> float:
        """Return the compute charged by completed searches and gate records."""
        spent = 0.0
        for record in self.events("search"):
            payload = record.get("payload", {})
            if payload.get("status") == "completed":
                spent += float(payload.get("cost", 0.0))
        for record in self.events("gate"):
            spent += float(record.get("payload", {}).get("cost", 0.0))
        return spent


class MemoryLedger(Ledger):
    """A ledger kept in memory for simulated studies: the same records and hash chain, nothing on disk."""

    def __init__(self) -> None:
        """Start an empty ledger that never touches the file system."""
        super().__init__(Path("memory-ledger"), [])

    def _store(self, line: str) -> None:
        """Keep the record in memory only."""
        del line
