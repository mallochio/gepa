"""Counted seed pairs read back from the ledger."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

from gepa.oa.study.ledger import Ledger
from gepa.oa.study.synthetic import Rung

if TYPE_CHECKING:
    from gepa.oa.study.spec import Study

ITEM_SCORES_MISSING = (
    "the claim covers seeds and items, but the evaluator recorded no per-item scores; return "
    "EvaluationResult(metrics=..., info={'item_scores': [...]}) with one score per evaluation item, "
    "or set Claim(covers='seeds')"
)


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


def recorded_item_scores(info: Any) -> list[float]:
    """Return the per-item scores a run recorded in its ``info``, or nothing when it recorded none."""
    values = info.get("item_scores") if isinstance(info, dict) else None
    if isinstance(values, (list, tuple)) and values and all(isinstance(value, (int, float)) for value in values):
        return [float(value) for value in values]
    return []


def _item_scores(ledger: Ledger, rung: Rung) -> dict[tuple[str, int], list[float]]:
    """Index each counted run's recorded per-item scores by arm name and seed."""
    scores: dict[tuple[str, int], list[float]] = {}
    for payload in counted_payloads(ledger, rung):
        values = recorded_item_scores(payload.get("info"))
        if values:
            scores[(str(payload.get("arm")), int(payload.get("seed", -1)))] = values
    return scores


def item_improvements(study: Study, ledger: Ledger, rung: Rung) -> list[list[float]]:
    """Return per-seed rows of per-item improvements, or nothing unless every seed pair scored the same items.

    An evaluator opts in by returning ``info={"item_scores": [...]}`` with one score per evaluation item, in the
    same order for both arms and every seed.
    """
    scores = _item_scores(ledger, rung)
    seeds = pair_seeds(study, rung, scores)
    lengths = {len(scores[(arm.name, seed)]) for arm in (study.baseline, study.treatment) for seed in seeds}
    if len(seeds) < 2 or len(lengths) != 1:
        return []
    sign = 1.0 if study.claim.direction == "higher" else -1.0
    return [
        [
            sign * (treat - base)
            for base, treat in zip(
                scores[(study.baseline.name, seed)], scores[(study.treatment.name, seed)], strict=True
            )
        ]
        for seed in seeds
    ]
