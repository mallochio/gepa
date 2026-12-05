"""The two-seed pilot behind ``Study.check()``."""

from __future__ import annotations

import statistics
from typing import TYPE_CHECKING

from gepa.oa.study.entities import Arm, EvaluationResult, RunContext, as_evaluation_result
from gepa.oa.study.item_baseline import pilot_lines
from gepa.oa.study.item_scores import recorded_item_scores, shape_problem
from gepa.oa.study.search import Search

if TYPE_CHECKING:
    from gepa.oa.study.spec import Study


def _pilot_result(study: Study, arm: Arm, context: RunContext) -> tuple[EvaluationResult | None, str | None]:
    """Evaluate one arm once and return its result, or the reason the pilot stops."""
    try:
        result = study.evaluator(arm.candidate, context)
    except Exception as exc:
        return None, f"{arm.name} raised {type(exc).__name__}: {exc}"
    evaluated = as_evaluation_result(result)
    problem = shape_problem(evaluated.info) if study.claim.covers == "seeds_and_items" else None
    return (evaluated, None) if problem is None else (None, f"{arm.name}: {problem}")


def pilot_run(study: Study, seeds: int = 2) -> tuple[dict[str, dict[str, float]], float | None, list[str]]:
    """Evaluate a few paired seeds on the first rung and return metrics, SD, and what the item scores show."""
    rung = study.ladder.rungs[0]
    arms = (study.baseline,) if isinstance(study.treatment, Search) else (study.baseline, study.treatment)
    metrics: dict[str, dict[str, float]] = {arm.name: {} for arm in arms}
    items: dict[str, list[dict[str, float]]] = {arm.name: [] for arm in arms}
    deltas: list[float] = []
    first = study.ladder.first_seed + rung.cap
    for seed in range(seeds):
        for arm in arms:
            context = RunContext(rung=rung, arm=arm, seed=first + seed, split=study.splits.dev, study=study)
            evaluated, problem = _pilot_result(study, arm, context)
            if evaluated is None:
                return metrics, None, [f"  pilot        {problem}"]
            metrics[arm.name] = {str(key): float(value) for key, value in evaluated.metrics.items()}
            items[arm.name].append(recorded_item_scores(evaluated.info))
        if len(arms) == 2:
            claim = [metrics[arm.name].get(study.claim.metric, 0.0) for arm in arms]
            deltas.append(claim[1] - claim[0])
    observed = statistics.stdev(deltas) if len(deltas) > 1 else None
    span = f"{first}-{first + seeds - 1}"
    subject = f"{seeds} paired seeds {span} on {rung.label}; observed paired SD {observed or 0:.4g}"
    line = f"  pilot        {subject}" if len(arms) == 2 else "  pilot        search treatment resolved at run"
    return metrics, observed, [line, *pilot_lines(study, items)]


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
