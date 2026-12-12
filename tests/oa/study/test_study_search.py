"""Search-then-confirm tests with the GEPA engine and an offline reflection LM."""

from __future__ import annotations

from inspect import getclosurevars
from pathlib import Path

import pytest

from gepa.oa.study import (
    Arm,
    Claim,
    EvaluationResult,
    Guard,
    Ladder,
    Ledger,
    RunContext,
    Search,
    Split,
    Splits,
    Study,
    Verdict,
    run_study,
    split_disjointness_check,
)
from gepa.oa.study import runner as runner_module
from gepa.oa.study.simulation import default_ladder

SEED_CODE = "def solve(xs):\n    return list(xs)\n"
SORTED_CODE = "def solve(xs):\n    return sorted(xs)\n"

SEARCH_ITEMS = (
    {"id": "s0", "xs": [3, 1, 2]},
    {"id": "s1", "xs": [5, 4]},
    {"id": "s2", "xs": [2, 2, 1]},
    {"id": "s3", "xs": [8, 6, 7, 5]},
)
CONFIRM_ITEMS = (
    {"id": "c0", "xs": [9, 7, 8]},
    {"id": "c1", "xs": [1, 3, 2, 4]},
    {"id": "c2", "xs": [6, 5]},
    {"id": "c3", "xs": [10, 0, 3]},
    {"id": "c4", "xs": [7, 7, 1]},
    {"id": "c5", "xs": [4, 2, 8, 6]},
)


class FakeReflectionLM:
    """A deterministic, network-free reflection model for the GEPA engine."""

    total_cost = 0.0
    total_tokens_in = 0
    total_tokens_out = 0

    def __call__(self, *args: object, **kwargs: object) -> str:
        del args, kwargs
        return SORTED_CODE

    def spec_fingerprint(self) -> dict[str, str]:
        return {"response": SORTED_CODE}


def evaluate(candidate: str, context: RunContext) -> EvaluationResult:
    """Score a candidate on a search example or one held-out confirm example."""
    item = context.example
    if item is None:
        item = context.split.items[context.seed % len(context.split.items)]
    assert isinstance(item, dict)
    namespace: dict[str, object] = {}
    try:
        exec(candidate, namespace)
        solve = namespace["solve"]
        assert callable(solve)
        score = 1.0 if solve(list(item["xs"])) == sorted(item["xs"]) else 0.0
    except Exception:
        score = 0.0
    return EvaluationResult(
        metrics={"accuracy": score, "quality": score},
        info={"id": item["id"], "split": context.split.name},
    )


def _search() -> Search:
    return Search(
        seed=SEED_CODE,
        engine="gepa",
        rung="screen-0.8B",
        max_evals=16,
        seed_number=1000,
        cost_per_eval=1.0,
        engine_config={
            "reflection": {"reflection_lm": FakeReflectionLM(), "reflection_minibatch_size": 1},
            "engine": {"seed": 1000, "parallel": False, "cache_evaluation": False},
        },
    )


def _make_study(*, evaluate_fn=evaluate, budget: float = 120.0) -> Study:
    return Study(
        name="public-sorting",
        hypothesis="A candidate that sorts the public integer lists beats the identity seed.",
        baseline=Arm("baseline", SEED_CODE),
        treatment=_search(),
        evaluator=evaluate_fn,
        splits=Splits(
            dev=Split("search", SEARCH_ITEMS),
            held_out=Split("confirm", CONFIRM_ITEMS),
        ),
        preflight=(split_disjointness_check(),),
        ladder=Ladder(rungs=default_ladder(), budget=budget),
        claim=Claim(
            metric="accuracy",
            direction="higher",
            smallest_effect=0.5,
            expected_seed_sd=0.2,
            guards=(Guard("quality", 0.01),),
            bootstrap_resamples=100,
        ),
    )


def _run_with_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[object, dict[str, object], list[RunContext]]:
    contexts: list[RunContext] = []
    base_evaluate = evaluate

    def recording_evaluate(candidate: str, context: RunContext) -> EvaluationResult:
        contexts.append(context)
        return base_evaluate(candidate, context)

    captured: dict[str, object] = {}
    real_optimize = runner_module.optimize_anything

    def capture_optimize(*args: object, **kwargs: object):
        captured.update(kwargs)
        return real_optimize(*args, **kwargs)

    monkeypatch.setattr(runner_module, "optimize_anything", capture_optimize)
    result = run_study(_make_study(evaluate_fn=recording_evaluate), tmp_path)
    return result, captured, contexts


def test_search_uses_only_the_search_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result, captured, contexts = _run_with_capture(tmp_path, monkeypatch)

    assert result.verdict is Verdict.CONFIRMED
    assert captured["dataset"] == list(SEARCH_ITEMS)
    assert captured["valset"] == list(SEARCH_ITEMS)
    assert captured.get("test_set") is None
    closure = getclosurevars(captured["evaluator"]).nonlocals
    assert not any(isinstance(value, (Study, Splits)) for value in closure.values())
    config = captured["config"]
    assert config.engine == "gepa"
    assert config.max_evals == 16

    optimizer_contexts = [context for context in contexts if context.seed == 1000]
    confirm_contexts = [context for context in contexts if context.split.name == "confirm"]
    assert optimizer_contexts
    assert {context.split.name for context in optimizer_contexts} == {"search"}
    assert all(not hasattr(context, "study") for context in contexts)
    assert all(context.split.items == SEARCH_ITEMS for context in optimizer_contexts)
    assert all(context.split.items == CONFIRM_ITEMS for context in confirm_contexts)
    assert {context.seed for context in confirm_contexts} == set(range(6))
    assert {context.example["id"] for context in optimizer_contexts if context.example is not None} <= {
        item["id"] for item in SEARCH_ITEMS
    }
    assert all(context.example is None for context in confirm_contexts)
    assert all(
        context.arm.name == "baseline" or str(context.arm.candidate).strip() == SORTED_CODE.strip()
        for context in confirm_contexts
    )


def test_search_records_handoff_and_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result, _, _ = _run_with_capture(tmp_path, monkeypatch)

    assert result.verdict is Verdict.CONFIRMED
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    search = ledger.last("search")
    handoff = ledger.last("handoff")
    assert search is not None
    assert handoff is not None
    assert search["payload"]["status"] == "completed"
    assert search["payload"]["split"] == "search"
    assert search["payload"]["rung"] == "screen-0.8B"
    assert 0 < search["payload"]["evals_used"] <= 16
    assert search["payload"]["cost"] == search["payload"]["evals_used"]
    assert handoff["payload"]["source"] == "search"
    assert handoff["payload"]["candidate"] == search["payload"]["best_candidate"]
    assert ledger.sealed_open_count() == 1
    event_names = [event["event"] for event in ledger.events()]
    assert event_names.index("search") < event_names.index("handoff") < event_names.index("sealed_open")

    runs = ledger.run_records()
    assert all(run["status"] == "counted" for run in runs.values())
    treatment_runs = [run for run in runs.values() if run["arm"] == "treatment"]
    assert treatment_runs
    assert all(run["metrics"]["accuracy"] == 1.0 for run in treatment_runs)
    _assert_budget(ledger, search["payload"]["cost"])


def _assert_budget(ledger: Ledger, search_cost: float) -> None:
    verdict = ledger.last("verdict")
    assert verdict is not None
    budget = verdict["payload"]["budget"]
    gate_cost = sum(event["payload"].get("cost", 0.0) for event in ledger.events("gate"))
    assert budget["spent"] == pytest.approx(search_cost + gate_cost)
    assert budget["spent"] <= budget["total"]
    assert budget["remaining"] >= 0.0


def test_search_spec_hash_is_stable_across_equivalent_studies() -> None:
    assert _make_study().spec_hash() == _make_study().spec_hash()


def test_search_run_is_not_repeated_on_resume(tmp_path: Path) -> None:
    study = _make_study()

    first = run_study(study, tmp_path)
    before = len(Ledger.open(tmp_path / "ledger.jsonl").entries)
    second = run_study(study, tmp_path)
    after = Ledger.open(tmp_path / "ledger.jsonl")

    assert first.verdict is Verdict.CONFIRMED
    assert second.verdict is first.verdict
    assert len(after.entries) == before
    assert len(after.events("search")) == 1
    assert len(after.events("handoff")) == 1


def test_search_budget_is_charged_before_the_ladder(tmp_path: Path) -> None:
    result = run_study(_make_study(budget=105.0), tmp_path)

    assert result.verdict is Verdict.UNAFFORDABLE
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    assert ledger.events("search") == []
    gate = ledger.last("gate")
    assert gate is not None
    assert gate["payload"]["action"] == "unaffordable"


def test_search_defaults_to_the_default_ladders_screen_rung() -> None:
    study = Study(
        name="default-search",
        hypothesis="The search improves the score.",
        baseline=Arm("baseline", SEED_CODE),
        treatment=Search(seed=SEED_CODE),
        evaluator=evaluate,
        splits=Splits(Split("dev", SEARCH_ITEMS), Split("held-out", CONFIRM_ITEMS)),
    )

    assert isinstance(study.treatment, Search)
    assert study.treatment.rung == study.ladder.rungs[0].label == "screen"
