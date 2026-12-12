"""Resolve a study's treatment, running search before the ladder when needed."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from gepa.oa.config import OptimizeAnythingConfig
from gepa.oa.study.checks import _run_preflight
from gepa.oa.study.gates import Verdict
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.search import Search
from gepa.oa.study.spec import Arm, RunContext, Study, as_evaluation_result
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.verdict import StudyResult, _record_verdict


def _search_evaluator(study: Study, search: Search, rung: Rung) -> Callable[..., tuple[float, dict[str, Any]]]:
    """Adapt the study evaluator to optimize_anything's evaluator signature."""
    evaluator, split = study.evaluator, study.splits.dev
    metric, lower_is_better = study.claim.metric, study.claim.direction == "lower"
    arm_name, seed = search.name, search.seed_number

    def evaluate(candidate: Any, example: Any | None = None, **kwargs: Any) -> tuple[float, dict[str, Any]]:
        """Score one search candidate on the search split."""
        del kwargs
        context = RunContext(rung=rung, arm=Arm(arm_name, candidate), seed=seed, split=split, example=example)
        result = as_evaluation_result(evaluator(candidate, context))
        score = float(result.metrics[metric])
        return (-score if lower_is_better else score), {"metrics": result.metrics, **result.info}

    return evaluate


def _search_budget_stop(study: Study, ledger: Ledger, search: Search) -> StudyResult | None:
    """Stop as unaffordable when search plus the ladder exceeds the budget."""
    budget = study.ladder.budget
    if budget is None:
        return None
    planned_search = search.max_evals * search.cost_per_eval
    planned_ladder = sum(rung.cost for rung in study.ladder.rungs)
    if planned_search + planned_ladder <= budget:
        return None
    reason = f"search cap {planned_search:.4g} plus ladder {planned_ladder:.4g} exceeds budget {budget:.4g}"
    ledger.append(
        "gate",
        {
            "action": "unaffordable",
            "reason": reason,
            "planned_search_cost": planned_search,
            "planned_ladder_cost": planned_ladder,
            "budget_total": budget,
        },
    )
    return _record_verdict(study, ledger, Verdict.UNAFFORDABLE, reason)


def _search_config(study: Study, search: Search, search_dir: Path) -> OptimizeAnythingConfig:
    """Return the optimize_anything configuration for a search run."""
    return OptimizeAnythingConfig(
        engine=search.engine,
        name=f"{study.name}-search",
        max_evals=search.max_evals,
        engine_config=search.engine_config,
        output_dir=str(search_dir),
        run_dir=str(search_dir / "engine"),
    )


def _run_optimizer(study: Study, search: Search, rung: Rung, search_dir: Path, optimizer: Callable[..., Any]) -> Any:
    """Run optimize_anything on the search split."""
    return optimizer(
        seed_candidate=search.seed,
        evaluator=_search_evaluator(study, search, rung),
        dataset=list(study.splits.search.items),
        valset=list(study.splits.search.items),
        objective=study.hypothesis,
        config=_search_config(study, search, search_dir),
    )


def _best_candidate(result: Any, fallback: str) -> str:
    """Return the winning candidate, or the seed when search returned none."""
    best = getattr(result, "best_candidate", fallback)
    if not isinstance(best, str) or not best:
        return fallback
    return best


def _evals_used(result: Any) -> int:
    """Return the number of evaluations the engine charged."""
    evals_used = int(getattr(result, "total_evals", 0) or 0)
    if evals_used == 0:
        metadata = getattr(result, "metadata", {}) or {}
        evals_used = int(metadata.get("budget", {}).get("used", 0))
    return evals_used


def _handoff(study: Study, ledger: Ledger, search: Search, previous: dict[str, Any], best: str) -> Arm:
    """Return the handoff arm, recording it on first resume."""
    handoff = ledger.last("handoff")
    if handoff is None:
        ledger.append(
            "handoff",
            {"arm": search.name, "candidate": best, "source": "search", "search_seq": previous.get("seq")},
        )
    elif isinstance(handoff.get("payload", {}).get("candidate"), str):
        best = handoff["payload"]["candidate"]
    return Arm(search.name, best)


def _resume_search(study: Study, ledger: Ledger, search: Search) -> tuple[Arm | None, StudyResult | None]:
    """Return a completed search arm, or an error from a crashed one."""
    previous = ledger.last("search")
    if previous is None:
        return None, None
    payload = previous.get("payload", {})
    if payload.get("status") == "crashed":
        reason = f"previous search crashed: {payload.get('reason', '')}"
        return None, _record_verdict(study, ledger, Verdict.INADMISSIBLE, reason)
    best = payload.get("best_candidate")
    if not isinstance(best, str) or not best:
        return None, _record_verdict(study, ledger, Verdict.INADMISSIBLE, "search has no winning candidate")
    return _handoff(study, ledger, search, previous, best), None


def _search_crash(study: Study, ledger: Ledger, search: Search, exc: Exception) -> StudyResult:
    """Record a crashed search and return its verdict."""
    reason = f"{type(exc).__name__}: {exc}"
    ledger.append("search", {"status": "crashed", "engine": search.engine, "reason": reason})
    return _record_verdict(study, ledger, Verdict.INADMISSIBLE, f"search crashed: {reason}")


def _search_payload(study: Study, search: Search, best: str, evals_used: int, cost: float) -> dict[str, Any]:
    """Return the completed-search ledger payload."""
    budget_before = study.ladder.budget
    return {
        "status": "completed",
        "engine": search.engine,
        "rung": search.rung,
        "split": study.splits.search.name,
        "seed_number": search.seed_number,
        "max_evals": search.max_evals,
        "evals_used": evals_used,
        "cost": cost,
        "budget_before": budget_before,
        "budget_after": None if budget_before is None else max(0.0, budget_before - cost),
        "best_candidate": best,
    }


def _record_search(study: Study, ledger: Ledger, search: Search, result: Any) -> Arm:
    """Record a completed search and its handoff arm."""
    best = _best_candidate(result, search.seed)
    evals_used = _evals_used(result)
    cost = evals_used * search.cost_per_eval
    ledger.append("search", _search_payload(study, search, best, evals_used, cost))
    ledger.append("handoff", {"arm": search.name, "candidate": best, "source": "search", "evals_used": evals_used})
    return Arm(search.name, best)


def _resolve_treatment(
    study: Study, ledger: Ledger, run_dir: Path, optimizer: Callable[..., Any]
) -> tuple[Arm | None, StudyResult | None]:
    """Return the fixed treatment arm, running search first when needed."""
    if not isinstance(study.treatment, Search):
        return study.treatment, None
    search = study.treatment
    rung = {rung.label: rung for rung in study.ladder.rungs}[search.rung]
    resumed, error = _resume_search(study, ledger, search)
    if error is not None:
        return None, error
    if resumed is not None:
        return resumed, None
    preflight = _run_preflight(study, ledger, rung, Arm("search-seed", search.seed))
    if preflight is not None:
        return None, preflight
    budget = _search_budget_stop(study, ledger, search)
    if budget is not None:
        return None, budget
    search_dir = run_dir / "search"
    search_dir.mkdir(parents=True, exist_ok=True)
    try:
        result = _run_optimizer(study, search, rung, search_dir, optimizer)
    except Exception as exc:
        return None, _search_crash(study, ledger, search, exc)
    return _record_search(study, ledger, search, result), None
