"""Seed-batch helpers for adaptive rung extensions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from gepa.oa.study.ledger import Ledger
from gepa.oa.study.spec import Arm
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.verdict import StudyResult

RunOne = Callable[[Arm, int], StudyResult | None]


def last_gate_payload(ledger: Ledger, rung: Rung) -> dict[str, Any] | None:
    """Return the latest gate record for one rung, if it has one."""
    for record in reversed(ledger.events("gate")):
        payload = record.get("payload", {})
        if payload.get("rung") == rung.label:
            return payload
    return None


def run_seeds(
    arms: tuple[Arm, ...], target: int, run_one: RunOne, *, first_seed: int = 0
) -> StudyResult | None:
    """Run every seed from ``first_seed`` up to ``target`` seeds, stopping on a terminal outcome."""
    for seed in range(first_seed, first_seed + target):
        for arm in arms:
            outcome = run_one(arm, seed)
            if outcome is not None:
                return outcome
    return None


def extend_target(ledger: Ledger, rung: Rung, target: int) -> int | None:
    """Return the next seed count after an extendable EXTEND, or None."""
    payload = last_gate_payload(ledger, rung)
    if payload is None or payload.get("action") != "extend" or target >= rung.cap:
        return None
    required: Any = payload.get("required_seeds")
    wanted = int(required) if isinstance(required, (int, float)) else target + 1
    return min(rung.cap, max(target + 1, wanted))
