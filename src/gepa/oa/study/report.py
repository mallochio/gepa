"""Plain-language summaries of a study's ledger."""

from __future__ import annotations

import statistics
from typing import Any

from gepa.oa.study.gates import Verdict
from gepa.oa.study.item_interval import seed_item_interval
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.pairs import item_improvements
from gepa.oa.study.skew import observed_skew, skew_line
from gepa.oa.study.spec import Study

SEED_ONLY = (
    "What the intervals cover: seed-to-seed variation on the evaluation items that were run. "
    "They do not cover how the result would change with a different sample of items."
)


def _arm_mean(study: Study, ledger: Ledger, rung: str, arm: str) -> float | None:
    """Return the mean claim metric for one arm at one rung."""
    values = [
        float(payload["metrics"][study.claim.metric])
        for payload in ledger.run_records().values()
        if payload.get("rung") == rung and payload.get("arm") == arm and payload.get("status") == "counted"
    ]
    return statistics.fmean(values) if values else None


def _gate_line(study: Study, ledger: Ledger, gate: dict[str, Any]) -> str:
    """Return one readable gate line."""
    rung = str(gate.get("rung", ""))
    action = str(gate.get("action", ""))
    baseline = _arm_mean(study, ledger, rung, study.baseline.name)
    treatment = _arm_mean(study, ledger, rung, study.treatment.name)
    if gate.get("estimate") is None or baseline is None or treatment is None:
        return f"  {rung}: {action} ({gate.get('reason', '')})"
    estimate = float(gate["estimate"])
    low = float(gate.get("ci_low", estimate))
    high = float(gate.get("ci_high", estimate))
    confidence = f"{(1.0 - study.claim.alpha):.0%}"
    return (
        f"  {rung}: {study.baseline.name} {baseline:.4f} -> {study.treatment.name} {treatment:.4f}; "
        f"effect {estimate:+.4f} ({confidence} CI {low:+.4f} to {high:+.4f}); {action}"
    )


def _coverage_lines(study: Study, ledger: Ledger) -> list[str]:
    """Say what the rung intervals cover, and add a seed-and-item interval when item scores were recorded."""
    lines = [SEED_ONLY]
    gated = {str(record["payload"].get("rung")) for record in ledger.events("gate") if "estimate" in record["payload"]}
    rungs = [rung for rung in study.ladder.rungs if rung.label in gated]
    if not rungs:
        return lines
    rung = rungs[-1]
    interval = seed_item_interval(item_improvements(study, ledger, rung), confidence=1.0 - study.claim.alpha)
    if interval is None:
        return lines
    confidence = f"{(1.0 - study.claim.alpha):.0%}"
    lines.append(
        f"  {rung.label}, also counting the choice of its {interval.items} items: effect {interval.estimate:+.4f} "
        f"({confidence} CI {interval.ci_low:+.4f} to {interval.ci_high:+.4f}); "
        "the verdict uses the seed-only interval above"
    )
    return lines


def format_summary(study: Study, ledger: Ledger, verdict: Verdict, reason: str) -> str:
    """Return the short human summary stored with a verdict."""
    direction = "lower" if study.claim.direction == "lower" else "higher"
    lines = [
        f"Gauntlet study: {study.name}",
        f"Claim: {study.hypothesis}",
        (
            f"Metric: {study.claim.metric} ({direction} is better); smallest effect {study.claim.smallest_effect:g}; "
            f"alpha {study.claim.alpha:g}; power {study.claim.target_power:g}"
        ),
        "Measured at each rung:",
    ]
    gate_lines = [_gate_line(study, ledger, record["payload"]) for record in ledger.events("gate")]
    lines.extend(gate_lines or ["  no rung was run"])
    if gate_lines:
        lines.extend(_coverage_lines(study, ledger))
        lines.append(skew_line(observed_skew(study, ledger)))
    lines.append(f"Verdict: {verdict.value.upper()}")
    lines.append(f"Why: {reason}")
    return "\n".join(lines)
