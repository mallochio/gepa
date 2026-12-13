"""The two-seed pilot behind ``Study.check()``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gepa.oa.study.entities import Arm, EvaluationResult, RunContext, Split, as_evaluation_result
from gepa.oa.study.estimates import sample_sd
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
    scores: dict[str, list[float | None]] = {arm.name: [] for arm in arms}
    deltas: list[float] = []
    first = study.ladder.first_seed + max(step.cap for step in study.ladder.rungs)
    for seed in range(seeds):
        for arm in arms:
            context = RunContext(rung=rung, arm=arm, seed=first + seed, split=study.splits.dev)
            evaluated, problem = _pilot_result(study, arm, context)
            if evaluated is None:
                return metrics, None, [f"  pilot        {problem}"]
            metrics[arm.name] = {str(key): float(value) for key, value in evaluated.metrics.items()}
            items[arm.name].append(recorded_item_scores(evaluated.info))
            scores[arm.name].append(evaluated.metrics.get(study.claim.metric))
        if len(arms) == 2:
            claim = [metrics[arm.name].get(study.claim.metric, 0.0) for arm in arms]
            deltas.append(claim[1] - claim[0])
    observed = sample_sd(deltas) if len(deltas) > 1 else None
    span = f"{first}-{first + seeds - 1}"
    subject = f"{seeds} paired seeds {span} on {rung.label}; observed paired SD {observed or 0:.4g}"
    line = f"  pilot        {subject}" if len(arms) == 2 else "  pilot        search treatment resolved at run"
    canaries = [
        *_seed_lines(scores, span, study.claim.covers),
        *_split_lines(study, first, scores[study.baseline.name][0]),
    ]
    return metrics, observed, [line, *canaries, *pilot_lines(study, items)]


def _seed_lines(scores: dict[str, list[float | None]], span: str, covers: str) -> list[str]:
    """Return a hint when every arm scored the claim metric the same at every pilot seed."""
    if any(len(runs) < 2 or len(set(runs)) > 1 for runs in scores.values()):
        return []
    advice = (
        ""
        if covers == "seeds_and_items"
        else "; if the evaluator is deterministic, the seed-only interval has no noise in it, "
        'so use Claim(covers="seeds_and_items")'
    )
    return [
        f"  pilot seeds  warning: each arm scored the same at seeds {span}, so the evaluator may ignore the seed. "
        f"Pass context.seed to training and sampling{advice}"
    ]


def _split_lines(study: Study, seed: int, full: float | None) -> list[str]:
    """Return a hint when the baseline scores the second half of dev exactly as it scores all of dev.

    An evaluator that raises on half of dev reads the split, so it gets no hint.
    """
    items = study.splits.dev.items
    if len(items) < 2:
        return []
    half = Split(study.splits.dev.name, items[len(items) // 2 :], study.splits.dev.cluster_key)
    rung = study.ladder.rungs[0]
    context = RunContext(rung=rung, arm=study.baseline, seed=seed, split=half)
    evaluated, _ = _pilot_result(study, study.baseline, context)
    if evaluated is None or evaluated.metrics.get(study.claim.metric) != full:
        return []
    return [
        "  pilot split  warning: the baseline scored the second half of dev the same as all of it, so the evaluator "
        "may ignore context.split and score the same data at confirm. Read the items from context.split.items; "
        "if it already does, the two scores matched by chance"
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
