"""A campaign: every run directory for one question, with one look at each held-out set across all of them.

``run_study(study, campaign="runs/sft")`` runs a study in ``runs/sft/<spec hash>``, so a rerun of the same
spec lands in its own directory. A run directory under a campaign directory joins that campaign too.
The campaign keeps ``campaign.jsonl``, a hash-chained record of each study it admitted, each refusal, and
each held-out opening with the hash of the ``sealed_open`` record in that study's ledger. Before a study
runs and again before its held-out split opens, the campaign refuses a study whose held-out items another
run directory already opened, and a ledger that no longer holds an opening the campaign recorded.
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from gepa.oa.study.fingerprint import canonical_json
from gepa.oa.study.gates import Verdict
from gepa.oa.study.ledger import Ledger, LedgerIntegrityError
from gepa.oa.study.spec import Study
from gepa.oa.study.verdict import SpecChangedError, StudyResult, _record_verdict

if sys.platform != "win32":
    import fcntl

CAMPAIGN_FILE = "campaign.jsonl"


def _lock(handle: Any) -> None:
    """Hold an exclusive lock on an open file until it closes, where the platform offers one."""
    if sys.platform != "win32":
        fcntl.flock(handle, fcntl.LOCK_EX)


def _content_digest(split: Any) -> str:
    """Return a SHA-256 digest of a split's items by their content alone: no split key, name, or order."""
    if hasattr(split, "digest"):
        return split.digest
    entries = sorted(canonical_json(item) for item in split.items)
    return hashlib.sha256("\n".join(entries).encode()).hexdigest()


def _verified(path: Path) -> Ledger:
    """Open the campaign record, first dropping an incomplete last line that a crash cut short.

    A record that fails its check raises before any study is written, with how to repair it.
    """
    data = path.read_bytes()
    complete = data[: data.rfind(b"\n") + 1]
    torn = len(data) - len(complete)
    if torn:
        with path.open("r+b") as handle:
            handle.truncate(len(complete))
    try:
        record = Ledger.open(path)
    except (LedgerIntegrityError, UnicodeDecodeError) as exc:
        raise LedgerIntegrityError(
            f"{path} fails its check ({exc}), so nothing was run or written to the study. To repair it, restore "
            "campaign.jsonl from a backup. Without one, the held-out items it recorded are no longer protected: "
            "move the folder aside and start a new campaign with fresh held-out items. Never edit it by hand."
        ) from exc
    if torn:
        record.append("torn_line_dropped", {"bytes": torn})
    return record


class Campaign:
    """The directory that holds the run directories for one question, and its record."""

    def __init__(self, root: str | Path) -> None:
        """Bind the campaign to its directory; the record is created on first use."""
        self.root = Path(root)
        self.path = self.root / CAMPAIGN_FILE
        self._open: Ledger | None = None

    @classmethod
    def around(cls, run_dir: Path) -> Campaign | None:
        """Return the campaign whose directory holds ``run_dir``, if any."""
        resolved = run_dir.resolve()
        for parent in (resolved, *resolved.parents):
            if (parent / CAMPAIGN_FILE).is_file():
                return cls(parent)
        return None

    @classmethod
    def locate(
        cls, study: Study, run_dir: str | Path | None, campaign: str | Path | None
    ) -> tuple[Path, Campaign | None]:
        """Return the run directory and campaign for ``run_study``: the spec's directory in ``campaign``, or ``run_dir``."""
        if campaign is not None and run_dir is None:
            try:
                spec_hash = study.spec_hash()
            except ValueError as exc:
                raise SpecChangedError(
                    f"the spec can no longer be hashed ({exc}), so nothing was run or written"
                ) from exc
            return Path(campaign) / spec_hash[:12], cls(campaign)
        if run_dir is not None and campaign is None:
            return Path(run_dir), cls.around(Path(run_dir))
        raise TypeError("run_study() takes a run directory or campaign=, exactly one of them")

    @contextmanager
    def _record(self) -> Iterator[Ledger]:
        """Yield the verified campaign record, locked against other studies; reentrant for the holder."""
        if self._open is not None:
            yield self._open
            return
        self.root.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            _lock(handle)
            self._open = _verified(self.path)
            try:
                yield self._open
            finally:
                self._open = None

    def verify(self) -> None:
        """Check the record now, so a damaged one stops a run before it writes anything to its study."""
        with self._record():
            pass

    def catch_up(self, study: Study, ledger: Ledger) -> None:
        """Record the confirm-rung runs, verdict, and openings of a finished study that a failed write left out."""
        with self._record() as record:
            run = ledger.path.parent.resolve().relative_to(self.root.resolve()).as_posix()
            _record_writes(record, run, study, ledger)
            _record_openings(record, run, _content_digest(study.splits.held_out), ledger)

    def _note_write(self, run: str, study: Study, record: dict[str, Any]) -> None:
        """Record the hash of a confirm-rung run or a verdict as the study's ledger writes it."""
        if _recorded(study, record):
            with self._record() as campaign:
                campaign.append("record", {"run": run, "event": record["event"], "head": record["hash"]})

    def gate(
        self, study: Study, ledger: Ledger, open_split: Callable[[Callable[[], None]], StudyResult | None] | None = None
    ) -> StudyResult | None:
        """Refuse a study the campaign does not admit; with ``open_split``, call it with the claim to make before opening."""
        with self._record() as record:
            run = ledger.path.parent.resolve().relative_to(self.root.resolve()).as_posix()
            digest = _content_digest(study.splits.held_out)
            ledger.on_write = lambda written: self._note_write(run, study, written)
            if not any(entry["payload"].get("run") == run for entry in record.events("study")):
                record.append("study", {"run": run, "name": study.name, "spec_hash": study.spec_hash()})
            problem = _problem(record, run, digest, ledger)
            if problem is not None:
                record.append("refused", {"run": run, "reason": problem})
                return _record_verdict(study, ledger, Verdict.INADMISSIBLE, problem)
            _record_writes(record, run, study, ledger)
            if open_split is None:
                _record_openings(record, run, digest, ledger)
                return None

            def claim() -> None:
                """Record the claim on these held-out items, once, just before the split opens."""
                if not any(entry["payload"]["run"] == run for entry in record.events("opening_started")):
                    record.append("opening_started", {"run": run, "held_out": digest})

            outcome = open_split(claim)
            _record_openings(record, run, digest, ledger)
            return outcome


def _problem(record: Ledger, run: str, digest: str, ledger: Ledger) -> str | None:
    """Return why the campaign refuses this run directory, or ``None``."""
    held = {entry["hash"] for entry in ledger.entries}
    for entry in record.events("opening"):
        opening = entry["payload"]
        if opening["run"] == run and opening["head"] not in held:
            return (
                f"the ledger no longer holds the held-out opening the campaign recorded ({opening['head'][:12]}); "
                "it was cut back, deleted, or replaced"
            )
    for entry in record.events("record"):
        written = entry["payload"]
        if written["run"] == run and written["head"] not in held:
            kind = "verdict" if written["event"] == "verdict" else "held-out run"
            return (
                f"the ledger no longer holds a {kind} the campaign recorded ({written['head'][:12]}); "
                "it was cut back, deleted, or replaced"
            )
    for entry in record.events("opening") + record.events("opening_started"):
        opening = entry["payload"]
        if opening["run"] != run and opening["held_out"] == digest:
            return (
                f"{opening['run']} already opened these held-out items in this campaign; a held-out set answers "
                "one question once. Use fresh held-out items"
            )
    return None


def _recorded(study: Study, entry: dict[str, Any]) -> bool:
    """Return whether a ledger record is a verdict or a run on the confirm rung, whatever its split is called."""
    confirm = {rung.label for rung in study.ladder.rungs if rung.role == "confirm"}
    return entry["event"] == "verdict" or (entry["event"] == "run" and entry["payload"].get("rung") in confirm)


def _record_writes(record: Ledger, run: str, study: Study, ledger: Ledger) -> None:
    """Record each confirm-rung run and verdict the ledger holds that the campaign has not recorded yet."""
    known = {entry["payload"]["head"] for entry in record.events("record") if entry["payload"]["run"] == run}
    for entry in ledger.entries:
        if _recorded(study, entry) and entry["hash"] not in known:
            record.append("record", {"run": run, "event": entry["event"], "head": entry["hash"]})


def _record_openings(record: Ledger, run: str, digest: str, ledger: Ledger) -> None:
    """Record each held-out opening in the ledger that the campaign has not recorded yet."""
    known = {entry["payload"]["head"] for entry in record.events("opening")}
    for entry in ledger.events("sealed_open"):
        if entry["hash"] not in known:
            record.append("opening", {"run": run, "held_out": digest, "head": entry["hash"]})
