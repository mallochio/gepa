"""Core preflight pack: harness integrity, deterministic replay, split isolation."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gepa.oa.study.preflight._types import CheckResult, FingerprintedCheck, PreflightCheck

if TYPE_CHECKING:
    from gepa.oa.study.spec import RunContext, Split, Study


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


def split_keys(split: Split) -> list[str]:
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


def split_disjointness_check() -> PreflightCheck:
    """Return the split-disjointness check as a reusable preflight check."""
    return PreflightCheck("core: splits disjoint", split_disjointness)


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
