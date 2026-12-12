"""Per-item scores a run records, matched across seeds and arms by item id.

An evaluator opts in by returning ``info={"item_scores": {item_id: score, ...}}``
with one score for every evaluation item. The id is anything stable that names
the item: a row id, a question id, or the item's position in its split. Scores
are matched by id, so the order in which a run lists its items does not matter.

A plain list of scores has no ids. Matching a list by position would silently
pair different items whenever one seed scored its items in another order, and
the interval that counts the choice of items would then shrink to about the
seed-only width without any error. A list is therefore refused with a message
that says how to add ids, and so is a run whose ids differ from the other runs
at its rung.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from gepa.oa.study.ledger import Ledger
from gepa.oa.study.pairs import counted_payloads, pair_seeds
from gepa.oa.study.synthetic import Rung

if TYPE_CHECKING:
    from gepa.oa.study.spec import Study

SCORE_LIMIT = 1e50
_HOW = "return EvaluationResult(metrics=..., info={'item_scores': {item_id: score, ...}}) with one score per evaluation item"
ITEM_SCORES_MISSING = (
    f"the claim covers seeds and items, but the evaluator recorded no per-item scores; {_HOW}, "
    "or set Claim(covers='seeds')"
)
ITEM_IDS_MISSING = (
    "the evaluator recorded item scores as a list, without item ids, so they cannot be matched across seeds and "
    f"arms; {_HOW}, keyed by a stable id for each item such as its row id or its position in the split"
)
ITEM_SCORES_UNREADABLE = (
    f"the evaluator's item scores must be a non-empty mapping from distinct item ids to numbers; {_HOW}"
)
OLDER_RUN = (
    "an earlier run at this rung recorded item scores without item ids; finish the study on the version that "
    "started it, or start a new study in a new run directory"
)


def recorded_item_scores(info: Any) -> dict[str, float]:
    """Return a run's per-item scores by item id, or nothing when it recorded none, recorded them without ids, or one is not finite or is larger than SCORE_LIMIT in size."""
    values = info.get("item_scores") if isinstance(info, dict) else None
    if not isinstance(values, Mapping) or not values:
        return {}
    scores = {str(key): value for key, value in values.items()}
    if len(scores) != len(values) or not all(isinstance(value, (int, float)) for value in scores.values()):
        return {}
    try:
        floats = {key: float(value) for key, value in scores.items()}
    except OverflowError:
        return {}
    return floats if all(abs(value) <= SCORE_LIMIT for value in floats.values()) else {}


def _has_item_scores(info: Any) -> bool:
    """Return whether a run recorded item scores in any form."""
    return isinstance(info, dict) and info.get("item_scores") is not None


def shape_problem(info: Any) -> str | None:
    """Return why one run's item scores are unusable on their own, if they are."""
    if not _has_item_scores(info):
        return ITEM_SCORES_MISSING
    if isinstance(info["item_scores"], (list, tuple)):
        return ITEM_IDS_MISSING
    return None if recorded_item_scores(info) else ITEM_SCORES_UNREADABLE


def mismatch(scores: Mapping[str, float], other: Mapping[str, float], other_run: str) -> str | None:
    """Return how one run's item ids differ from another run's, if they do."""
    missing = sorted(set(other) - set(scores))
    extra = sorted(set(scores) - set(other))
    if not missing and not extra:
        return None
    parts = []
    if missing:
        parts.append(f"{len(missing)} of that run's items are missing here, for example {missing[0]!r}")
    if extra:
        parts.append(f"{len(extra)} items here are not in that run, for example {extra[0]!r}")
    return (
        f"item ids do not match run {other_run}: {'; '.join(parts)}. "
        "Every seed and both arms must score the same items under the same ids"
    )


def run_problem(info: Any, rung: str, runs: Mapping[str, Mapping[str, Any]]) -> str | None:
    """Return why a new run's item scores cannot be used beside the rung's earlier runs, if they cannot."""
    problem = shape_problem(info)
    if problem is not None:
        return problem
    for key, payload in runs.items():
        if payload.get("rung") != rung or payload.get("status") != "counted":
            continue
        if not _has_item_scores(payload.get("info")):
            continue
        earlier = recorded_item_scores(payload.get("info"))
        return mismatch(recorded_item_scores(info), earlier, key) if earlier else OLDER_RUN
    return None


def _by_run(ledger: Ledger, rung: Rung) -> dict[tuple[str, int], dict[str, float]]:
    """Index each counted run's item scores by arm name and seed."""
    scores: dict[tuple[str, int], dict[str, float]] = {}
    for payload in counted_payloads(ledger, rung):
        values = recorded_item_scores(payload.get("info"))
        if values:
            scores[(str(payload.get("arm")), int(payload.get("seed", -1)))] = values
    return scores


def item_table(study: Study, ledger: Ledger, rung: Rung) -> tuple[list[list[float]], list[list[float]]] | None:
    """Return per-seed rows of per-item scores for the baseline and for the treatment, matched by item id.

    The answer is None unless at least two seed pairs scored the same set of item ids.
    """
    scores = _by_run(ledger, rung)
    seeds = pair_seeds(study, rung, scores)
    arms = (study.baseline.name, study.treatment.name)
    if len(seeds) < 2:
        return None
    ids = list(scores[(arms[0], seeds[0])])
    if any(set(scores[(arm, seed)]) != set(ids) for arm in arms for seed in seeds):
        return None
    baseline, treatment = ([[scores[(arm, seed)][item] for item in ids] for seed in seeds] for arm in arms)
    return baseline, treatment


def item_improvements(study: Study, ledger: Ledger, rung: Rung) -> list[list[float]]:
    """Return per-seed rows of per-item improvements, or nothing unless every seed pair scored the same items."""
    table = item_table(study, ledger, rung)
    if table is None:
        return []
    sign = 1.0 if study.claim.direction == "higher" else -1.0
    return [
        [sign * (treat - base) for base, treat in zip(base_row, treat_row, strict=True)]
        for base_row, treat_row in zip(*table, strict=True)
    ]


def unmatched_reason(study: Study, ledger: Ledger, rung: Rung) -> str | None:
    """Return why a rung's recorded item scores could not be matched, or None when none were recorded or they match."""
    payloads = [payload for payload in counted_payloads(ledger, rung) if _has_item_scores(payload.get("info"))]
    if not payloads or item_table(study, ledger, rung) is not None:
        return None
    if any(not recorded_item_scores(payload["info"]) for payload in payloads):
        return ITEM_IDS_MISSING
    first = payloads[0]
    for payload in payloads[1:]:
        problem = mismatch(
            recorded_item_scores(payload["info"]), recorded_item_scores(first["info"]), str(first["key"])
        )
        if problem is not None:
            return f"in run {payload['key']}, {problem}"
    return "fewer than two seed pairs recorded item scores"
