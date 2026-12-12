"""End-to-end tests for confirm-mode study execution."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from _confirm_helpers import (
    CrashingEvaluator,
    ExcludingEvaluator,
    GuardDropEvaluator,
    InterruptingEvaluator,
    make_effect,
    make_study,
)

from gepa.oa.study import (
    CheckResult,
    Ledger,
    LedgerIntegrityError,
    PreflightCheck,
    RunContext,
    SyntheticArmEvaluator,
    Verdict,
    open_confirm_split,
    run_study,
)
from gepa.oa.study.preflight.core import deterministic_replay


def test_evaluator_only_receives_held_out_items_at_confirm(tmp_path: Path) -> None:
    base_evaluator = SyntheticArmEvaluator(make_effect())
    seen = []
    ledger_path = tmp_path / "ledger.jsonl"

    def evaluate(candidate: object, context: RunContext):
        """Record what an evaluator can read without changing its scores."""
        seen.append((context, Ledger.open(ledger_path).sealed_open_count() == 1))
        return base_evaluator(candidate, context)

    study = make_study(evaluator=evaluate, preflight=(deterministic_replay(evaluate),))
    assert run_study(study, tmp_path).verdict is Verdict.CONFIRMED
    assert Ledger.open(ledger_path).sealed_open_count() == 1
    assert {(context.rung.role, opened) for context, opened in seen} == {
        ("screen", False),
        ("scale", False),
        ("confirm", False),
        ("confirm", True),
    }
    for context, opened in seen:
        assert not hasattr(context, "study") and context.example is None
        assert not hasattr(context.rung, "study") and not hasattr(context.rung, "splits")
        assert context.split == (study.splits.held_out if opened else study.splits.dev)


def test_pilot_and_custom_preflight_only_receive_dev_items(tmp_path: Path) -> None:
    base_evaluator = SyntheticArmEvaluator(make_effect())
    seen, checked = [], []

    def evaluate(candidate: object, context: RunContext):
        """Record each pilot evaluation and then score it normally."""
        seen.append(context)
        return base_evaluator(candidate, context)

    def check(candidate: object, context: RunContext) -> CheckResult:
        """Capture the input to a researcher-supplied preflight check."""
        del candidate
        checked.append(context)
        return CheckResult(True, "ok")

    study = make_study(evaluator=evaluate, preflight=(PreflightCheck("probe", check),))
    study.check()
    dev = study.splits.dev.items
    assert {context.split.items for context in seen} == {dev, dev[len(dev) // 2 :]}
    assert all(not hasattr(context, "study") for context in seen)

    assert run_study(study, tmp_path).verdict is Verdict.CONFIRMED
    assert {context.rung.role for context in checked} == {"screen", "scale", "confirm"}
    assert all(not hasattr(context, "study") and context.split == study.splits.dev for context in checked)


def test_confirm_run_registers_and_reads_the_verdict(tmp_path: Path) -> None:
    study = make_study()

    result = run_study(study, tmp_path)

    assert result.verdict is Verdict.CONFIRMED
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    assert ledger.verify() is None
    events = ledger.events()
    assert events[0]["event"] == "registration"
    assert events[-1]["event"] == "verdict"
    event_names = [event["event"] for event in events]
    assert "preflight" in event_names[: event_names.index("run")]
    registration = ledger.last("registration")
    verdict = ledger.last("verdict")
    assert registration is not None
    assert verdict is not None
    assert registration["payload"]["spec_hash"] == study.spec_hash()
    assert verdict["payload"]["spec_hash"] == study.spec_hash()
    assert verdict["payload"]["verdict"] == "confirmed"


def test_confirm_run_covers_every_arm_rung_and_seed(tmp_path: Path) -> None:
    study = make_study()

    result = run_study(study, tmp_path)

    assert result.verdict is Verdict.CONFIRMED
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    events = ledger.events()
    runs = ledger.run_records()
    assert len(runs) == 36
    assert len(set(runs)) == 36
    assert all(payload["status"] == "counted" for payload in runs.values())
    assert {(payload["arm"], payload["rung"], payload["seed"]) for payload in runs.values()} == {
        (arm, rung.label, seed)
        for arm in (study.baseline.name, study.treatment.name)
        for rung in study.ladder.rungs
        for seed in range(rung.seeds)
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
    study = make_study()
    run_dir = tmp_path / "manual-open"

    assert open_confirm_split(study, run_dir) is None
    result = run_study(study, run_dir)

    assert result.verdict is Verdict.CONFIRMED
    ledger = Ledger.open(run_dir / "ledger.jsonl")
    assert ledger.sealed_open_count() == 1
    assert len(ledger.run_records()) == 36


def test_second_run_returns_the_same_verdict_without_new_work(tmp_path: Path) -> None:
    study = make_study()
    first = run_study(study, tmp_path)
    before = len(Ledger.open(tmp_path / "ledger.jsonl").entries)

    second = run_study(study, tmp_path)

    after = len(Ledger.open(tmp_path / "ledger.jsonl").entries)
    assert second.verdict is first.verdict
    assert before == after


def test_interrupted_run_resumes_and_skips_completed_entries(tmp_path: Path) -> None:
    clean_evaluator = InterruptingEvaluator(make_effect(), interrupt_after=None)
    clean = run_study(make_study(evaluator=clean_evaluator), tmp_path / "clean")

    interrupted_evaluator = InterruptingEvaluator(make_effect(), interrupt_after=7)
    study = make_study(evaluator=interrupted_evaluator)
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


def test_spec_edited_during_the_run_is_inadmissible(tmp_path: Path) -> None:
    def tamper(candidate: object, context: RunContext) -> CheckResult:
        del candidate, context
        object.__setattr__(study, "name", "edited-after-registration")
        return CheckResult(True, "ok")

    study = make_study(preflight=(PreflightCheck("tamper spec", tamper),))
    result = run_study(study, tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    verdict = ledger.last("verdict")
    assert verdict is not None
    assert verdict["payload"]["verdict"] == "inadmissible"
    assert "spec hash changed" in verdict["payload"]["reason"]


def test_opening_the_confirm_split_twice_is_inadmissible(tmp_path: Path) -> None:
    study = make_study()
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

    study = make_study(preflight=(PreflightCheck("fail preflight", fail),))
    result = run_study(study, tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    preflight = ledger.last("preflight")
    assert preflight is not None
    assert preflight["payload"]["passed"] is False
    assert preflight["payload"]["detail"] == "simulated preflight failure"
    assert ledger.events("run") == []


def test_power_check_rejects_six_seeds_that_cannot_reach_power() -> None:
    claim = replace(make_study().claim, expected_seed_sd=0.5)

    with pytest.raises(ValueError, match="claim cannot be confirmed"):
        make_study(claim=claim)


def test_power_check_applies_the_safety_margin_the_confirm_rung_uses() -> None:
    """Reject a plan whose confirm rung, which inflates the SD by the margin, could only end UNAFFORDABLE."""
    claim = replace(make_study().claim, smallest_effect=0.1, expected_seed_sd=0.085, sd_safety_margin=1.05)

    with pytest.raises(ValueError, match="claim cannot be confirmed"):
        make_study(claim=claim)
    make_study(claim=replace(claim, sd_safety_margin=1.0))


def test_later_rung_guard_violation_kills_without_a_second_effect_screen(tmp_path: Path) -> None:
    evaluator = GuardDropEvaluator(make_effect())
    result = run_study(make_study(evaluator=evaluator), tmp_path)

    assert result.verdict is Verdict.KILLED
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    gate = ledger.last("gate")
    assert gate is not None
    assert gate["payload"]["action"] == "kill"
    assert "quality" in gate["payload"]["reason"]


def test_excluded_run_is_recorded_and_not_counted(tmp_path: Path) -> None:
    evaluator = ExcludingEvaluator(make_effect(), excluded=("confirm-2B", "baseline", 0))
    result = run_study(make_study(evaluator=evaluator), tmp_path)

    assert result.verdict is Verdict.CONFIRMED
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    records = ledger.run_records()
    excluded = [payload for payload in records.values() if payload["status"] == "excluded"]
    assert len(excluded) == 1
    assert excluded[0]["reason"] == "declared exclusion for test"
    assert sum(payload["status"] == "counted" for payload in records.values()) == 35


def test_crashed_run_is_recorded_with_reason_and_inadmissible(tmp_path: Path) -> None:
    evaluator = CrashingEvaluator(make_effect(), crashed=("screen-0.8B", "baseline", 0))
    result = run_study(make_study(evaluator=evaluator), tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    crashed = [payload for payload in ledger.run_records().values() if payload["status"] == "crashed"]
    assert len(crashed) == 1
    assert "simulated evaluator crash" in crashed[0]["reason"]
    verdict = ledger.last("verdict")
    assert verdict is not None
    assert verdict["payload"]["verdict"] == "inadmissible"


def test_ledger_hash_chain_detects_a_changed_record(tmp_path: Path) -> None:
    run_study(make_study(), tmp_path)
    path = tmp_path / "ledger.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[1])
    record["payload"]["detail"] = "tampered"
    lines[1] = json.dumps(record, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(LedgerIntegrityError):
        Ledger.open(path)
