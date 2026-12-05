"""The two-seed pilot behind ``Study.check()``."""

from __future__ import annotations

import statistics
from typing import TYPE_CHECKING

from gepa.oa.study.entities import Arm, RunContext, as_evaluation_result
from gepa.oa.study.pairs import ITEM_SCORES_MISSING, recorded_item_scores
from gepa.oa.study.search import Search

if TYPE_CHECKING:
    from gepa.oa.study.spec import Study


def _pilot_metrics(study: Study, arm: Arm, context: RunContext) -> tuple[dict[str, float], str | None]:
    """Evaluate one arm once and return its metrics, or the reason the pilot stops."""
    try:
        result = study.evaluator(arm.candidate, context)
    except Exception as exc:
        return {}, f"{arm.name} raised {type(exc).__name__}: {exc}"
    evaluated = as_evaluation_result(result)
    if study.claim.covers == "seeds_and_items" and not recorded_item_scores(evaluated.info):
        return {}, f"{arm.name}: {ITEM_SCORES_MISSING}"
    return {str(key): float(value) for key, value in evaluated.metrics.items()}, None


def pilot_run(study: Study, seeds: int = 2) -> tuple[dict[str, dict[str, float]], float | None, list[str]]:
    """Evaluate a few paired seeds on the first rung and return metrics and SD."""
    rung = study.ladder.rungs[0]
    arms = (study.baseline,) if isinstance(study.treatment, Search) else (study.baseline, study.treatment)
    metrics: dict[str, dict[str, float]] = {arm.name: {} for arm in arms}
    deltas: list[float] = []
    first = study.ladder.first_seed + rung.cap
    for seed in range(seeds):
        values: dict[str, float] = {}
        for arm in arms:
            context = RunContext(rung=rung, arm=arm, seed=first + seed, split=study.splits.dev, study=study)
            returned, problem = _pilot_metrics(study, arm, context)
            if problem is not None:
                return metrics, None, [f"  pilot        {problem}"]
            metrics[arm.name] = returned
            values[arm.name] = returned.get(study.claim.metric, 0.0)
        if len(arms) == 2:
            deltas.append(values[study.treatment.name] - values[study.baseline.name])
    observed = statistics.stdev(deltas) if len(deltas) > 1 else None
    span = f"{first}-{first + seeds - 1}"
    subject = f"{seeds} paired seeds {span} on {rung.label}; observed paired SD {observed or 0:.4g}"
    line = f"  pilot        {subject}" if len(arms) == 2 else "  pilot        search treatment resolved at run"
    return metrics, observed, [line]


def metric_lines(study: Study, metrics: dict[str, dict[str, float]]) -> list[str]:
    """Return the metrics returned by each arm in the pilot."""
    if not metrics:
        return []
    keys = sorted(set().union(*(values.keys() for values in metrics.values())))
    lines = ["  metrics"]
    for arm, values in metrics.items():
        missing = sorted({study.claim.metric, *(guard.name for guard in study.claim.guards)} - set(values))
        detail = "missing " + ", ".join(missing) if missing else "required metrics present"
        rendered = ", ".join(f"{key}={values.get(key, float('nan')):.4g}" for key in keys)
        lines.append(f"    {arm}: {rendered} ({detail})")
    return lines
