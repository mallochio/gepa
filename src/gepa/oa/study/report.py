"""Plain-language summaries of a study's ledger."""

from __future__ import annotations

import statistics
from typing import Any

from gepa.oa.study.gates import Verdict
from gepa.oa.study.item_baseline import ItemBaseline, item_baseline
from gepa.oa.study.item_interval import SEEDS_AND_ITEMS, ItemInterval, rung_item_interval
from gepa.oa.study.item_scores import item_table, unmatched_reason
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.pairs import counted_payloads
from gepa.oa.study.skew import observed_skew, skew_line
from gepa.oa.study.spec import Study
from gepa.oa.study.synthetic import Rung

SEED_ONLY = (
    "What the intervals cover: seed-to-seed variation on the evaluation items that were run. "
    "They do not cover how the result would change with a different sample of items."
)
RUNG_LINES_SEED_ONLY = (
    "What the intervals cover: each rung line above covers seed-to-seed variation on the evaluation items that "
    "were run. The first screen's kill and the confirm verdict use an interval that also counts the choice of items."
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


def _item_line(study: Study, rung: Rung, interval: ItemInterval, baseline: ItemBaseline | None) -> str:
    """Return the seed-and-item interval of one rung, how the baseline did on its items, and what the interval decided."""
    confidence = f"{(1.0 - study.claim.alpha):.0%}"
    line = (
        f"  {rung.label}, also counting the choice of its {interval.items} items: effect {interval.estimate:+.4f} "
        f"({confidence} CI {interval.ci_low:+.4f} to {interval.ci_high:+.4f}); "
    )
    if baseline is not None:
        line += f"{baseline.describe()}; "
    if study.claim.covers != SEEDS_AND_ITEMS:
        return line + "the verdict uses the seed-only interval above"
    if rung.role != "confirm":
        return line + "a first screen kills only when this interval's upper bound is below smallest_effect"
    return line + (
        "this interval decided the verdict. It covers both a fresh set of seeds and a fresh sample of items like these"
    )


def _item_lines(study: Study, ledger: Ledger, rung: Rung) -> list[str]:
    """Return the seed-and-item interval of one rung with any warning, or why recorded item scores gave none."""
    interval = rung_item_interval(study, ledger, rung)
    table = item_table(study, ledger, rung)
    if interval is None or table is None:
        reason = unmatched_reason(study, ledger, rung)
        return [] if reason is None else [f"  {rung.label}: no interval that counts the choice of items; {reason}"]
    baseline = item_baseline(*table, study.claim.direction)
    lines = [_item_line(study, rung, interval, baseline)]
    caution = None if baseline is None else baseline.caution(before_registering=False)
    if caution is not None:
        lines.append(f"Item warning: {caution}.")
    return lines


def _seed_lines(study: Study, ledger: Ledger, rung: Rung) -> list[str]:
    """Warn when each arm scored the same at every seed of a rung, so its seed-only interval holds no noise."""
    payloads = counted_payloads(ledger, rung)
    scores: dict[str, set[float]] = {}
    for payload in payloads:
        scores.setdefault(str(payload["arm"]), set()).add(float(payload["metrics"][study.claim.metric]))
    if len(payloads) < 4 or any(len(values) > 1 for values in scores.values()):
        return []
    advice = (
        ""
        if study.claim.covers == "seeds_and_items"
        else '; for a deterministic evaluator, Claim(covers="seeds_and_items") counts the choice of items'
    )
    return [
        f"Seed warning: each arm scored the same at every seed of {rung.label}, so the evaluator ignores the seed or "
        f"is deterministic. The seed-only interval has no noise in it{advice}."
    ]


def _coverage_lines(study: Study, ledger: Ledger) -> list[str]:
    """Say what the rung intervals cover, and add a seed-and-item interval when item scores were recorded."""
    lines = [SEED_ONLY if study.claim.covers != SEEDS_AND_ITEMS else RUNG_LINES_SEED_ONLY]
    gated = {str(record["payload"].get("rung")) for record in ledger.events("gate") if "estimate" in record["payload"]}
    rungs = [rung for rung in study.ladder.rungs if rung.label in gated]
    if not rungs:
        return lines
    return lines + _seed_lines(study, ledger, rungs[-1]) + _item_lines(study, ledger, rungs[-1])


def _purpose_lines(study: Study) -> list[str]:
    """Return why the study exists, the population it speaks for, and what each arm changes, when stated."""
    stated = (("Why this study", study.why), ("Population", study.population))
    lines = [f"{label}: {text}" for label, text in stated if text]
    arms = [(arm.name, getattr(arm, "change", "")) for arm in (study.baseline, study.treatment)]
    if any(change for _, change in arms):
        lines.append("Arms: " + "; ".join(f"{name} ({change or 'no change stated'})" for name, change in arms))
    return lines


def format_summary(study: Study, ledger: Ledger, verdict: Verdict, reason: str) -> str:
    """Return the short human summary stored with a verdict."""
    direction = "lower" if study.claim.direction == "lower" else "higher"
    lines = [
        f"Gauntlet study: {study.name}",
        f"Claim: {study.hypothesis}",
        *_purpose_lines(study),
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
