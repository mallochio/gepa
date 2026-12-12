"""Crash-injection and exhaustive small-ladder invariants."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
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
    Rung,
    Split,
    Splits,
    Study,
    SyntheticArmEvaluator,
    Verdict,
    open_confirm_split,
    run_study,
)
from gepa.oa.study.gates import EffectType
from gepa.oa.study.simulation import effect_for_sd_ratio


BAD_RESULTS: dict[str, Callable[[EvaluationResult], object]] = {
    "string guard in a mapping": lambda result: {**result.metrics, "quality": "diverged"},
    "None metric in a mapping": lambda result: {**result.metrics, "score": None},
    "integer too large for a float in a mapping": lambda result: {**result.metrics, "quality": 10**500},
    "integer too large for a float in an EvaluationResult": lambda result: EvaluationResult(
        metrics={**result.metrics, "quality": 10**500}
    ),
    "guard missing from a mapping": lambda result: {"score": result.metrics["score"]},
    "empty mapping": lambda result: {},
    "list instead of a result": lambda result: [result.metrics["score"]],
}


def _study() -> Study:
    return Study(
        name="invariants",
        hypothesis="The treatment improves the score.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=SyntheticArmEvaluator(effect_for_sd_ratio(0.25, EffectType.CONSTANT, magnitude=0.2)),
        splits=Splits(Split("search", tuple(range(10))), Split("confirm", tuple(range(10, 20)))),
        claim=Claim(metric="score", smallest_effect=0.1, expected_seed_sd=0.02, guards=(Guard("quality", 0.01),)),
        ladder=Ladder(
            rungs=(
                Rung("screen", 1.0, 8, 4, 1.0, "screen"),
                Rung("confirm", 2.0, 8, 4, 2.0, "confirm"),
            ),
            budget=3.0,
        ),
    )


def test_clean_run_accounts_for_every_run_and_opens_the_split_once(tmp_path: Path) -> None:
    result = run_study(_study(), tmp_path)
    ledger = Ledger.open(tmp_path / "ledger.jsonl")

    assert result.verdict is Verdict.CONFIRMED
    assert ledger.sealed_open_count() == 1
    records = ledger.run_records()
    assert len(records) == 16
    assert len(set(records)) == 16
    assert ledger.spent_budget() <= 3.0
    assert all(record["status"] in {"counted", "excluded", "crashed"} for record in records.values())


def test_a_second_open_is_inadmissible_and_keeps_one_open_record(tmp_path: Path) -> None:
    study = _study()
    assert open_confirm_split(study, tmp_path) is None
    second = open_confirm_split(study, tmp_path)

    assert second is not None
    assert second.verdict is Verdict.INADMISSIBLE
    assert Ledger.open(tmp_path / "ledger.jsonl").sealed_open_count() == 1


def test_budget_shortfall_stops_before_any_run(tmp_path: Path) -> None:
    study = _study()
    short = study
    object.__setattr__(short, "ladder", Ladder(rungs=study.ladder.rungs, budget=0.0))
    result = run_study(short, tmp_path)

    assert result.verdict is Verdict.UNAFFORDABLE
    assert Ledger.open(tmp_path / "ledger.jsonl").events("run") == []


def test_crash_at_every_append_resumes_to_the_clean_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clean = run_study(_study(), tmp_path / "clean")
    total = len(Ledger.open(tmp_path / "clean" / "ledger.jsonl").entries)
    original = Ledger.append

    for crash_at in range(1, total + 1):
        run_dir = tmp_path / f"crash-{crash_at}"
        calls = 0

        def crashing(self, event, payload=None, *, _limit=crash_at):
            nonlocal calls
            calls += 1
            if calls == _limit:
                raise RuntimeError("injected crash")
            return original(self, event, payload)

        monkeypatch.setattr(Ledger, "append", crashing)
        with pytest.raises(RuntimeError, match="injected crash"):
            run_study(_study(), run_dir)
        monkeypatch.setattr(Ledger, "append", original)
        resumed = run_study(_study(), run_dir)
        assert resumed.verdict is clean.verdict, crash_at
        assert Ledger.open(run_dir / "ledger.jsonl").spent_budget() <= 3.0


def test_ladder_seed_offset_controls_the_seeds_actually_run(tmp_path: Path) -> None:
    study = _study()
    offset = Ladder(rungs=study.ladder.rungs, first_seed=1000, budget=3.0)
    object.__setattr__(study, "ladder", offset)
    result = run_study(study, tmp_path)
    records = Ledger.open(tmp_path / "ledger.jsonl").run_records()

    assert result.verdict is Verdict.CONFIRMED
    assert {payload["seed"] for payload in records.values()} == {1000, 1001, 1002, 1003}


def test_check_pilot_starts_after_the_largest_seed_cap_of_any_rung() -> None:
    study = Study(
        name="pilot-cap",
        hypothesis="The treatment improves the score.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=SyntheticArmEvaluator(effect_for_sd_ratio(0.25, EffectType.CONSTANT, magnitude=0.2)),
        splits=Splits(Split("search", tuple(range(120))), Split("confirm", tuple(range(120, 240)))),
        claim=Claim(metric="score", smallest_effect=0.05, expected_seed_sd=0.02),
        ladder=Ladder(
            rungs=(
                Rung("screen", 1.0, 120, 4, 1.0, "screen"),
                Rung("scale", 2.0, 120, 4, 2.0, "scale", seed_cap=8),
                Rung("confirm", 4.0, 120, 4, 4.0, "confirm"),
            )
        ),
    )

    assert "pilot        2 paired seeds 8-9 on screen" in str(study.check())


def test_check_pilot_uses_seeds_outside_the_registered_range() -> None:
    study = _study()
    object.__setattr__(study, "ladder", Ladder(rungs=study.ladder.rungs, first_seed=1000, budget=3.0))

    report = study.check()

    assert "pilot        2 paired seeds 1004-1005" in str(report)


class _NonFinite(SyntheticArmEvaluator):
    """Return one non-finite score for one declared treatment run, and the synthetic score for every other run."""

    def __init__(self, value: float, rung: str, seed: int) -> None:
        super().__init__(effect_for_sd_ratio(0.25, EffectType.CONSTANT, magnitude=0.2))
        self.value = value
        self.at = (rung, seed)

    def __call__(self, candidate: object, context: RunContext) -> EvaluationResult:
        result = super().__call__(candidate, context)
        if (context.rung.label, context.seed) != self.at or context.arm.name != "treatment":
            return result
        return EvaluationResult(metrics={**result.metrics, "score": self.value}, info=result.info)


@pytest.mark.parametrize(("value", "rung", "seed"), [(float("nan"), "screen", 1), (float("inf"), "confirm", 0)])
def test_non_finite_metric_is_a_crashed_run_with_a_verdict(tmp_path: Path, value: float, rung: str, seed: int) -> None:
    study = replace(_study(), evaluator=_NonFinite(value, rung, seed))
    result = run_study(study, tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    assert f"metric 'score' is {value!r} for arm treatment at rung {rung}, seed {seed}" in result.reason
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    crashed = [payload for payload in ledger.run_records().values() if payload["status"] == "crashed"]
    assert [payload["key"] for payload in crashed] == [f"treatment|{rung}|{seed}"]
    opened = 1 if rung == "confirm" else 0
    assert ledger.sealed_open_count() == opened
    assert run_study(study, tmp_path).verdict is Verdict.INADMISSIBLE
    assert Ledger.open(tmp_path / "ledger.jsonl").sealed_open_count() == opened


class _BadResult:
    """Return the synthetic result, except for the treatment run at seed 0 of the confirm rung, which returns make_bad's value."""

    def __init__(self, make_bad: Callable[[EvaluationResult], object]) -> None:
        self.base = SyntheticArmEvaluator(effect_for_sd_ratio(0.25, EffectType.CONSTANT, magnitude=0.2))
        self.make_bad = make_bad

    def __call__(self, candidate: object, context: RunContext) -> object:
        result = self.base(candidate, context)
        if (context.rung.role, context.arm.name, context.seed) != ("confirm", "treatment", 0):
            return result
        return self.make_bad(result)


@pytest.mark.parametrize("make_bad", BAD_RESULTS.values(), ids=BAD_RESULTS.keys())
def test_a_bad_evaluator_result_is_a_crashed_run_with_one_verdict(
    tmp_path: Path, make_bad: Callable[[EvaluationResult], object]
) -> None:
    result = run_study(replace(_study(), evaluator=_BadResult(make_bad)), tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    crashed = [payload["key"] for payload in ledger.run_records().values() if payload["status"] == "crashed"]
    assert crashed == ["treatment|confirm|0"]
    assert ledger.sealed_open_count() == 1


def test_an_invalid_metric_at_confirm_says_the_held_out_look_is_used(tmp_path: Path) -> None:
    result = run_study(replace(_study(), evaluator=_BadResult(BAD_RESULTS["string guard in a mapping"])), tmp_path)

    assert "At rung confirm the held-out data is now open, so this study's one look is used." in result.reason


class _LoggedNonFinite(SyntheticArmEvaluator):
    """Return the synthetic metrics with non-finite values nested in the run's info."""

    def __call__(self, candidate: object, context: RunContext) -> EvaluationResult:
        result = super().__call__(candidate, context)
        info = {"curve": {"loss": [1.0, float("nan"), float("-inf")]}, "nested": [[float("inf")]]}
        return EvaluationResult(metrics=result.metrics, info=info)


def test_non_finite_info_is_stored_as_text_and_the_run_stands(tmp_path: Path) -> None:
    effect = effect_for_sd_ratio(0.25, EffectType.CONSTANT, magnitude=0.2)
    clean = run_study(_study(), tmp_path / "clean")
    logged = run_study(replace(_study(), evaluator=_LoggedNonFinite(effect)), tmp_path / "logged")

    assert logged.verdict is clean.verdict
    assert logged.reason == clean.reason
    run = next(iter(Ledger.open(tmp_path / "logged" / "ledger.jsonl").run_records().values()))
    assert run["info"] == {"curve": {"loss": [1.0, "nan", "-inf"]}, "nested": [["inf"]]}
