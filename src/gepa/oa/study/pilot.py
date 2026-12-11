"""The two-seed pilot behind ``Study.check()``."""

from __future__ import annotations

import statistics
from typing import TYPE_CHECKING

from gepa.oa.study.entities import Arm, EvaluationResult, RunContext, Split, as_evaluation_result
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
    results: dict[str, list[EvaluationResult]] = {arm.name: [] for arm in arms}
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
            results[arm.name].append(evaluated)
        if len(arms) == 2:
            claim = [metrics[arm.name].get(study.claim.metric, 0.0) for arm in arms]
            deltas.append(claim[1] - claim[0])
    observed = statistics.stdev(deltas) if len(deltas) > 1 else None
    span = f"{first}-{first + seeds - 1}"
    subject = f"{seeds} paired seeds {span} on {rung.label}; observed paired SD {observed or 0:.4g}"
    line = f"  pilot        {subject}" if len(arms) == 2 else "  pilot        search treatment resolved at run"
    canaries = [*_seed_lines(results, span), *_split_lines(study, first, results[study.baseline.name][0])]
    return metrics, observed, [line, *canaries, *pilot_lines(study, items)]


def _seed_lines(results: dict[str, list[EvaluationResult]], span: str) -> list[str]:
    """Return a warning when every arm returned the same result at every pilot seed."""
    if any(len(runs) < 2 or any(run != runs[0] for run in runs) for runs in results.values()):
        return []
    return [
        f"  pilot seeds  warning: each arm returned the same result at seeds {span}, so the evaluator ignores the seed. "
        "Pass context.seed to training and sampling; if the evaluator is deterministic, the seed-only interval has "
        'no noise in it, so use Claim(covers="seeds_and_items")'
    ]


def _split_lines(study: Study, seed: int, full: EvaluationResult) -> list[str]:
    """Return a warning when the baseline scores the second half of dev exactly as it scores all of dev."""
    items = study.splits.dev.items
    if len(items) < 2:
        return []
    half = Split(study.splits.dev.name, items[len(items) // 2 :], study.splits.dev.cluster_key)
    rung = study.ladder.rungs[0]
    context = RunContext(rung=rung, arm=study.baseline, seed=seed, split=half, study=study)
    evaluated, problem = _pilot_result(study, study.baseline, context)
    if evaluated is None:
        return [f"  pilot split  could not score half of dev: {problem}"]
    if evaluated != full:
        return []
    return [
        "  pilot split  warning: the baseline returned the same result on the second half of dev as on all of it, "
        "so the evaluator may ignore context.split and would score the same data at confirm. "
        "Read the items from context.split.items"
    ]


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
