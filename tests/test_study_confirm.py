"""End-to-end tests for confirm-mode study execution."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from gepa.oa.study import (
    Arm,
    CheckResult,
    Claim,
    EvaluationResult,
    Guard,
    Ladder,
    Ledger,
    LedgerIntegrityError,
    PreflightCheck,
    RunContext,
    RunExcludedError,
    Split,
    Splits,
    Study,
    SyntheticArmEvaluator,
    Verdict,
    open_confirm_split,
    run_study,
    split_disjointness_check,
)
from gepa.oa.study.gates import EffectType
from gepa.oa.study.simulation import default_ladder, effect_for_sd_ratio


def _effect():
    return effect_for_sd_ratio(0.25, EffectType.CONSTANT, magnitude=0.2)


def _study(
    *,
    evaluator: object | None = None,
    preflight: tuple[PreflightCheck, ...] | None = None,
    claim: Claim | None = None,
) -> Study:
    active_claim = claim or Claim(
        metric="score",
        direction="higher",
        min_effect=0.1,
        prior_sd=0.025,
        guards=(Guard("quality", 0.01),),
        bootstrap_resamples=100,
    )
    return Study(
        name="simulated-confirm",
        hypothesis="The treatment improves score over the baseline.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=evaluator or SyntheticArmEvaluator(_effect()),
        splits=Splits(
            search=Split("search", tuple(range(100))),
            confirm=Split("confirm", tuple(range(100, 200))),
        ),
        preflight=preflight if preflight is not None else (split_disjointness_check(),),
        ladder=Ladder(rungs=default_ladder(), budget=102.0),
        claim=active_claim,
    )


class InterruptingEvaluator(SyntheticArmEvaluator):
    def __init__(self, *args, interrupt_after: int | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.interrupt_after = interrupt_after
        self.calls = 0

    def __call__(self, candidate: object, context: RunContext):
        if self.interrupt_after is not None and self.calls >= self.interrupt_after:
            raise KeyboardInterrupt
        self.calls += 1
        return super().__call__(candidate, context)


class ExcludingEvaluator(SyntheticArmEvaluator):
    def __init__(self, *args, excluded: tuple[str, str, int], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.excluded = excluded

    def __call__(self, candidate: object, context: RunContext):
        key = (context.rung.label, context.arm.name, context.seed)
        if key == self.excluded:
            raise RunExcludedError("declared exclusion for test")
        return super().__call__(candidate, context)


class CrashingEvaluator(SyntheticArmEvaluator):
    def __init__(self, *args, crashed: tuple[str, str, int], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.crashed = crashed

    def __call__(self, candidate: object, context: RunContext):
        key = (context.rung.label, context.arm.name, context.seed)
        if key == self.crashed:
            raise RuntimeError("simulated evaluator crash")
        return super().__call__(candidate, context)


class GuardDropEvaluator(SyntheticArmEvaluator):
    def __call__(self, candidate: object, context: RunContext) -> EvaluationResult:
        result = super().__call__(candidate, context)
        if context.rung.label == "scale-2B" and context.arm.name == "treatment":
            metrics = dict(result.metrics)
            metrics["quality"] -= 0.5
            return EvaluationResult(metrics=metrics, info=result.info)
        return result


def test_confirm_mode_runs_preflight_rungs_gates_and_reads_the_ledger(tmp_path: Path) -> None:
    study = _study()

    result = run_study(study, tmp_path)

    assert result.verdict is Verdict.CONFIRMED
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    assert ledger.verify() is None
    events = ledger.events()
    assert events[0]["event"] == "registration"
    assert events[-1]["event"] == "verdict"
    assert "preflight" in [
        event["event"] for event in events[: events.index(next(e for e in events if e["event"] == "run"))]
    ]
    registration = ledger.last("registration")
    verdict = ledger.last("verdict")
    assert registration is not None
    assert verdict is not None
    assert registration["payload"]["spec_hash"] == study.spec_hash()
    assert verdict["payload"]["spec_hash"] == study.spec_hash()
    assert verdict["payload"]["verdict"] == "confirmed"

    runs = ledger.run_records()
    assert len(runs) == 36
    assert len(set(runs)) == 36
    assert all(payload["status"] == "counted" for payload in runs.values())
    assert {(payload["arm"], payload["rung"], payload["seed"]) for payload in runs.values()} == {
        (arm, rung.label, seed)
        for arm in (study.baseline.name, study.treatment.name)
        for rung in study.ladder.rungs
        for seed in range(rung.n_clusters)
    }

    sealed_index = next(index for index, event in enumerate(events) if event["event"] == "sealed_open")
    first_confirm_run = next(
        index
        for index, event in enumerate(events)
        if event["event"] == "run" and event["payload"]["rung"] == "confirm-2B"
    )
    assert sealed_index < first_confirm_run
    assert len(ledger.events("preflight")) == 6
    assert [event["payload"]["action"] for event in ledger.events("gate")] == ["promote", "promote", "confirm"]


def test_run_resumes_after_a_manual_confirm_open(tmp_path: Path) -> None:
    study = _study()
    run_dir = tmp_path / "manual-open"

    assert open_confirm_split(study, run_dir) is None
    result = run_study(study, run_dir)

    assert result.verdict is Verdict.CONFIRMED
    ledger = Ledger.open(run_dir / "ledger.jsonl")
    assert ledger.sealed_open_count() == 1
    assert len(ledger.run_records()) == 36


def test_second_run_returns_the_same_verdict_without_new_work(tmp_path: Path) -> None:
    study = _study()
    first = run_study(study, tmp_path)
    before = len(Ledger.open(tmp_path / "ledger.jsonl").entries)

    second = run_study(study, tmp_path)

    after = len(Ledger.open(tmp_path / "ledger.jsonl").entries)
    assert second.verdict is first.verdict
    assert before == after


def test_interrupted_run_resumes_and_skips_completed_entries(tmp_path: Path) -> None:
    clean_evaluator = InterruptingEvaluator(_effect(), interrupt_after=None)
    clean = run_study(_study(evaluator=clean_evaluator), tmp_path / "clean")

    interrupted_evaluator = InterruptingEvaluator(_effect(), interrupt_after=7)
    study = _study(evaluator=interrupted_evaluator)
    resume_dir = tmp_path / "resume"
    with pytest.raises(KeyboardInterrupt):
        run_study(study, resume_dir)

    before = Ledger.open(resume_dir / "ledger.jsonl")
    completed_before = len(before.run_records())
    assert 0 < completed_before < 36

    interrupted_evaluator.interrupt_after = None
    resumed = run_study(study, resume_dir)

    after = Ledger.open(resume_dir / "ledger.jsonl")
    assert resumed.verdict is clean.verdict
    assert len(after.run_records()) == 36
    assert len(set(after.run_records())) == 36
    assert interrupted_evaluator.calls == 36


def test_changed_spec_after_registration_is_inadmissible(tmp_path: Path) -> None:
    study = _study()
    run_study(study, tmp_path)

    changed = replace(study, claim=replace(study.claim, min_effect=0.3))
    result = run_study(changed, tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    verdict = ledger.last("verdict")
    assert verdict is not None
    assert verdict["payload"]["verdict"] == "inadmissible"
    assert "spec hash changed" in verdict["payload"]["reason"]


def test_spec_edited_during_the_run_is_inadmissible(tmp_path: Path) -> None:
    def tamper(candidate: object, context: RunContext) -> CheckResult:
        del candidate
        study = context.study
        assert study is not None
        object.__setattr__(study, "name", "edited-after-registration")
        return CheckResult(True, "ok")

    study = _study(preflight=(PreflightCheck("tamper spec", tamper),))
    result = run_study(study, tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    verdict = ledger.last("verdict")
    assert verdict is not None
    assert verdict["payload"]["verdict"] == "inadmissible"
    assert "spec hash changed" in verdict["payload"]["reason"]


def test_opening_the_confirm_split_twice_is_inadmissible(tmp_path: Path) -> None:
    study = _study()
    run_dir = tmp_path / "sealed"

    assert open_confirm_split(study, run_dir) is None
    second = open_confirm_split(study, run_dir)

    assert second is not None
    assert second.verdict is Verdict.INADMISSIBLE
    ledger = Ledger.open(run_dir / "ledger.jsonl")
    assert ledger.sealed_open_count() == 1
    assert ledger.last("verdict") is not None
    assert run_study(study, run_dir).verdict is Verdict.INADMISSIBLE


def test_preflight_failure_is_inadmissible_and_stops_before_runs(tmp_path: Path) -> None:
    def fail(candidate: object, context: RunContext) -> CheckResult:
        del candidate, context
        return CheckResult(False, "simulated preflight failure")

    study = _study(preflight=(PreflightCheck("fail preflight", fail),))
    result = run_study(study, tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    preflight = ledger.last("preflight")
    assert preflight is not None
    assert preflight["payload"]["passed"] is False
    assert preflight["payload"]["detail"] == "simulated preflight failure"
    assert ledger.events("run") == []


def test_power_check_stops_before_runs_when_six_seeds_are_not_enough(tmp_path: Path) -> None:
    claim = replace(_study().claim, prior_sd=0.5)
    result = run_study(_study(claim=claim), tmp_path)

    assert result.verdict is Verdict.UNAFFORDABLE
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    assert ledger.events("run") == []
    gate = ledger.last("gate")
    assert gate is not None
    assert gate["payload"]["action"] == "unaffordable"


def test_later_rung_guard_violation_kills_without_a_second_effect_screen(tmp_path: Path) -> None:
    evaluator = GuardDropEvaluator(_effect())
    result = run_study(_study(evaluator=evaluator), tmp_path)

    assert result.verdict is Verdict.KILLED
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    gate = ledger.last("gate")
    assert gate is not None
    assert gate["payload"]["action"] == "kill"
    assert "quality" in gate["payload"]["reason"]


def test_excluded_run_is_recorded_and_not_counted(tmp_path: Path) -> None:
    evaluator = ExcludingEvaluator(_effect(), excluded=("confirm-2B", "baseline", 0))
    result = run_study(_study(evaluator=evaluator), tmp_path)

    assert result.verdict is Verdict.CONFIRMED
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    records = ledger.run_records()
    excluded = [payload for payload in records.values() if payload["status"] == "excluded"]
    assert len(excluded) == 1
    assert excluded[0]["reason"] == "declared exclusion for test"
    assert sum(payload["status"] == "counted" for payload in records.values()) == 35


def test_crashed_run_is_recorded_with_reason_and_inadmissible(tmp_path: Path) -> None:
    evaluator = CrashingEvaluator(_effect(), crashed=("screen-0.8B", "baseline", 0))
    result = run_study(_study(evaluator=evaluator), tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    crashed = [payload for payload in ledger.run_records().values() if payload["status"] == "crashed"]
    assert len(crashed) == 1
    assert "simulated evaluator crash" in crashed[0]["reason"]
    verdict = ledger.last("verdict")
    assert verdict is not None
    assert verdict["payload"]["verdict"] == "inadmissible"


def test_ledger_hash_chain_detects_a_changed_record(tmp_path: Path) -> None:
    run_study(_study(), tmp_path)
    path = tmp_path / "ledger.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[1])
    record["payload"]["detail"] = "tampered"
    lines[1] = json.dumps(record, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(LedgerIntegrityError):
        Ledger.open(path)
