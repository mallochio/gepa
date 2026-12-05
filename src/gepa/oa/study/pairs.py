"""Counted seed pairs read back from the ledger."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

from gepa.oa.study.ledger import Ledger
from gepa.oa.study.synthetic import Rung

if TYPE_CHECKING:
    from gepa.oa.study.spec import Study


def counted_payloads(ledger: Ledger, rung: Rung) -> list[dict[str, Any]]:
    """Return counted run records for one rung."""
    return [
        payload
        for payload in ledger.run_records().values()
        if payload.get("rung") == rung.label and payload.get("status") == "counted"
    ]


def by_arm(payloads: Sequence[dict[str, Any]]) -> dict[tuple[str, int], dict[str, float]]:
    """Index counted metrics by arm name and seed."""
    indexed: dict[tuple[str, int], dict[str, float]] = {}
    for payload in payloads:
        arm = payload.get("arm")
        seed = payload.get("seed")
        metrics = payload.get("metrics")
        if isinstance(arm, str) and isinstance(seed, int) and isinstance(metrics, dict):
            indexed[(arm, seed)] = {str(key): float(value) for key, value in metrics.items()}
    return indexed


def pair_seeds(study: Study, rung: Rung, indexed: dict[tuple[str, int], Any]) -> list[int]:
    """Return seeds that have a counted run for both arms."""
    return [
        seed
        for seed in study.ladder.seed_values(rung.cap)
        if (study.baseline.name, seed) in indexed and (study.treatment.name, seed) in indexed
    ]


def counted_metrics(study: Study, ledger: Ledger, rung: Rung) -> tuple[list[float], list[float]]:
    """Return the paired metric vectors from counted runs at a rung."""
    indexed = by_arm(counted_payloads(ledger, rung))
    seeds = pair_seeds(study, rung, indexed)
    if len(seeds) < 2:
        raise ValueError(f"rung {rung.label} has only {len(seeds)} complete seed pairs")
    baseline = [indexed[(study.baseline.name, seed)][study.claim.metric] for seed in seeds]
    treatment = [indexed[(study.treatment.name, seed)][study.claim.metric] for seed in seeds]
    return baseline, treatment


def improvements(study: Study, ledger: Ledger, rung: Rung) -> list[float]:
    """Return each counted seed pair's improvement, positive when the treatment is better."""
    try:
        baseline, treatment = counted_metrics(study, ledger, rung)
    except (KeyError, ValueError):
        return []
    sign = 1.0 if study.claim.direction == "higher" else -1.0
    return [sign * (treat - base) for base, treat in zip(baseline, treatment, strict=True)]
