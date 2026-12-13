"""Core preflight pack: harness integrity, deterministic replay, split isolation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from types import FunctionType
from typing import TYPE_CHECKING, Any, cast
from weakref import WeakSet

from gepa.oa.study.fingerprint import canonical_json
from gepa.oa.study.preflight._types import CheckResult, FingerprintedCheck, PreflightCheck

if TYPE_CHECKING:
    from gepa.oa.study.spec import RunContext, Split, Study

HELD_OUT_CHECK = "core: held-out split used once"
_HELD_OUT_CHECKS: WeakSet[Callable[[Any, RunContext], CheckResult]] = WeakSet()


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 digest of a file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluation_harness_unchanged(path: str | Path, expected_hash: str) -> PreflightCheck:
    """Fail when the evaluation harness file no longer matches its registered hash."""

    def check(candidate: Any, context: RunContext) -> CheckResult:
        """Return whether the harness file still matches its hash."""
        del candidate, context
        try:
            actual = file_sha256(path)
        except OSError as exc:
            return CheckResult(False, f"could not hash {path}: {exc}")
        if actual != expected_hash:
            return CheckResult(False, f"evaluation harness hash changed: {actual} != {expected_hash}")
        return CheckResult(True, f"evaluation harness matches {expected_hash[:12]}")

    frozen = FingerprintedCheck(check, {"path": str(path), "expected_hash": expected_hash})
    return PreflightCheck("core: evaluation harness unchanged", frozen)


def deterministic_replay(evaluator: Any) -> PreflightCheck:
    """Run one evaluation twice at the same candidate, rung, and seed."""

    def check(candidate: Any, context: RunContext) -> CheckResult:
        """Return whether two identical evaluations agree."""
        try:
            first = evaluator(candidate, context)
            second = evaluator(candidate, context)
        except Exception as exc:
            return CheckResult(False, f"replay raised {type(exc).__name__}: {exc}")
        if first != second:
            return CheckResult(False, f"replay differs: {first!r} != {second!r}")
        return CheckResult(True, "one evaluation replayed deterministically")

    return PreflightCheck("core: deterministic replay", check)


def split_keys(split: Any) -> list[str]:
    """Return each item's declared cluster key, or its repr when unkeyed."""
    keys: list[str] = []
    for item in split.items:
        if split.cluster_key is not None:
            if isinstance(item, Mapping) and split.cluster_key in item:
                keys.append(str(item[split.cluster_key]))
                continue
            value = getattr(item, split.cluster_key, None)
            if value is not None:
                keys.append(str(value))
                continue
        keys.append(repr(item))
    return keys


def _loose(key: str) -> str:
    """Return a key with case and whitespace ignored, counting escaped newlines and tabs as whitespace."""
    for escape in ("\\n", "\\r", "\\t"):
        key = key.replace(escape, " ")
    return " ".join(key.casefold().split())


def _text_keys(split: Split) -> list[str]:
    """Return each item's key, using a plain-string item itself rather than its repr."""
    return [item if isinstance(item, str) else key for item, key in zip(split.items, split_keys(split), strict=True)]


def key_hash(key: str) -> str:
    """Return the SHA-256 of one item key, so overlap can be checked without revealing held-out items."""
    return hashlib.sha256(key.encode()).hexdigest()


def overlapping_keys(dev: Split, held_out: Any) -> list[str]:
    """Return the development keys that are also held-out keys; a referee's keys are compared by their hashes."""
    hashes = getattr(held_out, "key_hashes", None)
    if hashes is not None:
        return sorted({key for key in split_keys(dev) if key_hash(key) in hashes})
    return sorted(set(split_keys(dev)).intersection(split_keys(held_out)))


def near_duplicates(dev: Split, held_out: Any) -> list[str]:
    """Return held-out keys that differ from a development key only in case or whitespace; none for a referee."""
    if hasattr(held_out, "key_hashes"):
        return []
    exact = set(_text_keys(dev))
    loose = {_loose(key) for key in exact}
    return [key for key in _text_keys(held_out) if key not in exact and _loose(key) in loose]


def held_out_digest(split: Any) -> str:
    """Return the key-based digest the guard wrote before the content-only change, kept to recognise those records."""
    if hasattr(split, "digest"):
        return split.digest
    entries = sorted(canonical_json([key, item]) for key, item in zip(split_keys(split), split.items, strict=True))
    return hashlib.sha256("\n".join(entries).encode()).hexdigest()


def held_out_content_digest(split: Any) -> str:
    """Return a SHA-256 digest of a split's items by their content alone: no key, split name, or order.

    A referee declares this digest itself, so the items need not be on this machine.
    """
    if hasattr(split, "digest"):
        return split.digest
    entries = sorted(canonical_json(item) for item in split.items)
    return hashlib.sha256("\n".join(entries).encode()).hexdigest()


def _matches(record: dict[str, Any], fingerprint: str, digests: tuple[str, ...]) -> bool:
    """Return whether a ledger record opened, or passed this check on, the same held-out items."""
    payload = record["payload"]
    if record.get("event") == "sealed_open":
        return payload.get("fingerprint") == fingerprint
    check = record.get("event") == "preflight" and payload.get("check") == HELD_OUT_CHECK
    detail = str(payload.get("detail", ""))
    return check and bool(payload.get("passed")) and any(digest in detail for digest in digests)


def _opened_by(ledger: Path, fingerprint: str, digests: tuple[str, ...]) -> str | None:
    """Return the spec hash of a ledger that opened these held-out items, counting a damaged opening line as one."""
    spec_hash, opened, matched = None, False, False
    for line in ledger.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            opened = opened or '"sealed_open"' in line
            matched = matched or fingerprint in line
            continue
        if not isinstance(record, dict) or not isinstance(record.get("payload"), dict):
            continue
        if record.get("event") == "registration":
            spec_hash = record["payload"].get("spec_hash")
        opened = opened or record.get("event") == "sealed_open"
        matched = matched or _matches(record, fingerprint, digests)
    return str(spec_hash) if opened and matched else None


def held_out_used_once(runs: str | Path) -> PreflightCheck:
    """Fail at the confirm rung when a different spec already opened these held-out items in a ledger under ``runs``.

    The items match in any order, under any split name, and under any cluster key. Records the guard wrote
    before that change, with the key-based digest, still match the same keys.
    """
    root = Path(runs)

    def check(candidate: Any, context: RunContext) -> CheckResult:
        """Return whether any other spec's ledger under the directory opened the same held-out items."""
        del candidate
        study: Study | None = context.study
        if study is None:
            return CheckResult(False, "held-out check has no study context")
        if context.rung.role != "confirm":
            return CheckResult(True, "checked at the confirm rung")
        current = study.spec_hash()
        digests = (held_out_content_digest(study.splits.held_out), held_out_digest(study.splits.held_out))
        for ledger in sorted(root.rglob("ledger.jsonl")):
            opener = _opened_by(ledger, study.splits.held_out.fingerprint, digests)
            if opener is not None and opener != current:
                return CheckResult(
                    False,
                    f"{ledger.parent} already opened these held-out items under spec {opener[:12]}; a held-out split "
                    "answers one question once. Use fresh held-out items, or a different directory for a different question",
                )
        return CheckResult(True, f"no other spec opened held-out items {digests[0]} under {root}")

    _HELD_OUT_CHECKS.add(check)
    return PreflightCheck(HELD_OUT_CHECK, FingerprintedCheck(check, {"runs": str(root)}))


def split_disjointness(candidate: Any, context: RunContext) -> CheckResult:
    """Fail if the development and held-out splits overlap by the declared cluster key."""
    del candidate
    study: Study | None = getattr(context, "study", None)
    if study is None:
        return CheckResult(False, "split check has no study context")
    overlap = sorted(set(split_keys(study.splits.dev)).intersection(split_keys(study.splits.held_out)))
    if overlap:
        return CheckResult(False, f"development and held-out splits overlap on {overlap[:3]}")
    return CheckResult(True, "development and held-out splits are disjoint")


def referee_disjointness(candidate: Any, context: RunContext) -> CheckResult:
    """Fail if a development key hashes to a key the referee holds."""
    del candidate
    study: Study | None = getattr(context, "study", None)
    if study is None:
        return CheckResult(False, "split check has no study context")
    overlap = overlapping_keys(study.splits.dev, study.splits.held_out)
    if overlap:
        return CheckResult(False, f"development items {overlap[:3]} are also held by the referee")
    return CheckResult(True, "no development key matches a key the referee holds")


def split_disjointness_check(splits: Any = None) -> PreflightCheck:
    """Return the split-disjointness check; for a held-out split kept by a referee, it compares key hashes."""
    if splits is not None and hasattr(splits.held_out, "key_hashes"):
        return PreflightCheck("core: splits disjoint", referee_disjointness)
    return PreflightCheck("core: splits disjoint", split_disjointness)


def _study_check(check: PreflightCheck) -> Callable[[Any, RunContext], CheckResult] | None:
    """Select the original built-in callable, never a wrapper or a user-defined dispatch method."""
    callback = check.check
    if type(callback) is FingerprintedCheck:
        callback = cast(FingerprintedCheck, callback)._check
    if callback in (split_disjointness, referee_disjointness) or (
        type(callback) is FunctionType and callback in _HELD_OUT_CHECKS
    ):
        return callback
    return None


def core_pack(
    *,
    harness_path: str | Path,
    expected_hash: str,
    evaluator: Any,
) -> tuple[PreflightCheck, ...]:
    """The core pack: harness hash, deterministic replay, and split isolation."""
    return (
        evaluation_harness_unchanged(harness_path, expected_hash),
        deterministic_replay(evaluator),
        split_disjointness_check(),
    )
