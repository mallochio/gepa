"""Tests for the core and SFT preflight packs."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from gepa.oa.study import (
    Arm,
    Claim,
    EvaluationResult,
    Guard,
    Ladder,
    Ledger,
    RunContext,
    Split,
    Splits,
    Study,
    SyntheticArmEvaluator,
    Verdict,
    run_study,
)
from gepa.oa.study.entities import _StudyCheckContext
from gepa.oa.study.gates import EffectType
from gepa.oa.study.preflight import CheckResult, FingerprintedCheck, HookAdapter, PreflightCheck, core, sft
from gepa.oa.study.simulation import default_ladder, effect_for_sd_ratio

SEARCH_ITEMS = (
    {"id": "s0", "cluster": "a"},
    {"id": "s1", "cluster": "b"},
)
CONFIRM_ITEMS = (
    {"id": "c0", "cluster": "a"},
    {"id": "c1", "cluster": "b"},
)
EXPECTED_CHECKS = {
    "core: evaluation harness unchanged",
    "core: deterministic replay",
    "core: splits disjoint",
    "sft: response-token loss",
    "sft: chat template",
    "sft: overfit one batch",
    "sft: gradients on trainable parameters",
    "sft: finite gradients",
    "sft: resume matches uninterrupted",
}


def _sft_adapter(**overrides: object) -> HookAdapter:
    hooks = {
        "loss": lambda batch, mask: {"all": 0.7, "response": 0.7, "prompt": 0.0}[mask],
        "chat_prompt": lambda batch: "chat",
        "inference_prompt": lambda batch: "chat",
        "overfit_one_batch": lambda batch, steps, target_loss: True,
        "trainable_parameters": lambda: {"adapter"},
        "gradient_parameters": lambda: {"adapter"},
        "gradients_finite": lambda steps: True,
        "resume_matches": lambda: True,
    }
    hooks.update(overrides)
    return HookAdapter(hooks)


def _bad_sft_adapter() -> HookAdapter:
    return _sft_adapter(
        loss=lambda batch, mask: {"all": 0.7, "response": 0.8, "prompt": 0.2}[mask],
        chat_prompt=lambda batch: "train-only",
        overfit_one_batch=lambda batch, steps, target_loss: False,
        gradient_parameters=lambda: {"adapter", "frozen_head"},
        gradients_finite=lambda steps: False,
        resume_matches=lambda: False,
    )


def _make_study(*, preflight: tuple = ()) -> Study:
    effect = effect_for_sd_ratio(0.25, EffectType.CONSTANT, magnitude=0.2)
    return Study(
        name="preflight-study",
        hypothesis="The treatment improves score.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=SyntheticArmEvaluator(effect),
        splits=Splits(
            dev=Split("search", SEARCH_ITEMS, cluster_key="id"),
            held_out=Split("confirm", CONFIRM_ITEMS, cluster_key="id"),
        ),
        preflight=preflight,
        ladder=Ladder(rungs=default_ladder(), budget=102.0),
        claim=Claim(
            metric="score",
            direction="higher",
            smallest_effect=0.1,
            expected_seed_sd=0.025,
            guards=(Guard("quality", 0.01),),
            bootstrap_resamples=100,
        ),
    )


def _context(study: Study) -> RunContext:
    rung = study.ladder.rungs[0]
    return _StudyCheckContext(
        rung=rung,
        arm=study.baseline,
        seed=0,
        split=study.splits.search,
        study=study,
    )


def test_harness_check_detects_a_changed_file(tmp_path: Path) -> None:
    study = _make_study()
    context = _context(study)
    harness = tmp_path / "harness.py"
    harness.write_text("print('harness')\n", encoding="utf-8")
    check = core.evaluation_harness_unchanged(harness, core.file_sha256(harness))

    assert check.run("candidate", context).passed
    harness.write_text("print('changed')\n", encoding="utf-8")
    assert not check.run("candidate", context).passed


def test_replay_and_split_checks_reject_changes() -> None:
    study = _make_study()
    context = _context(study)
    assert core.deterministic_replay(study.evaluator).run("candidate", context).passed

    calls = 0

    def flaky(candidate: object, run_context: RunContext) -> EvaluationResult:
        del candidate, run_context
        nonlocal calls
        calls += 1
        return EvaluationResult(metrics={"score": float(calls)}, info={})

    assert not core.deterministic_replay(flaky).run("candidate", context).passed
    split_check = core.split_disjointness_check()
    assert split_check.run("candidate", context).passed
    overlapping = SimpleNamespace(
        splits=Splits(
            dev=Split("search", SEARCH_ITEMS, cluster_key="id"),
            held_out=Split("confirm", SEARCH_ITEMS, cluster_key="id"),
        )
    )
    context = _StudyCheckContext(
        rung=context.rung, arm=context.arm, seed=0, split=overlapping.splits.search, study=overlapping
    )
    assert not split_check.run("candidate", context).passed


def test_sft_pack_checks_six_training_properties() -> None:
    study = _make_study()
    context = _context(study)
    probe = _sft_adapter()
    checks = sft.sft_pack(probe, {"id": "batch"})

    assert len(checks) == 6
    assert all(check.run("candidate", context).passed for check in checks)

    bad = _bad_sft_adapter()
    bad_checks = {
        check.name: check.run("candidate", context)
        for check in (
            sft.response_token_loss(bad, {"id": "batch"}),
            sft.chat_template_matches_inference(bad, {"id": "batch"}),
            sft.overfits_one_batch(bad, {"id": "batch"}, steps=2, target_loss=0.1),
            sft.gradients_only_on_trainable(bad),
            sft.finite_gradients(bad, steps=2),
            sft.resume_matches_uninterrupted(bad),
        )
    }
    assert all(not result.passed for result in bad_checks.values())
    assert "response-only loss" in bad_checks["sft: response-token loss"].detail
    assert "chat template" in bad_checks["sft: chat template"].detail
    assert "did not reach" in bad_checks["sft: overfit one batch"].detail
    assert "non-trainable" in bad_checks["sft: gradients on trainable parameters"].detail
    assert "non-finite" in bad_checks["sft: finite gradients"].detail
    assert "diverged" in bad_checks["sft: resume matches uninterrupted"].detail


def test_core_and_sft_packs_run_end_to_end(tmp_path: Path) -> None:
    study = _make_study()
    harness = tmp_path / "harness.py"
    harness.write_text("print('harness')\n", encoding="utf-8")
    core_checks = core.core_pack(
        harness_path=harness,
        expected_hash=core.file_sha256(harness),
        evaluator=study.evaluator,
    )
    sft_checks = sft.sft_pack(_sft_adapter(), {"id": "batch"})
    study = replace(study, preflight=(*core_checks, *sft_checks))

    result = run_study(study, tmp_path / "run")

    assert result.verdict is Verdict.CONFIRMED
    ledger = Ledger.open(tmp_path / "run" / "ledger.jsonl")
    preflight = ledger.events("preflight")
    assert preflight
    assert all(event["payload"]["passed"] for event in preflight)
    assert {event["payload"]["check"] for event in preflight} == EXPECTED_CHECKS


def test_custom_check_cannot_inherit_held_out_access(tmp_path: Path) -> None:
    def read_held_out(candidate: object, context: RunContext) -> CheckResult:
        """Try to get held-out items through a normal check argument."""
        del candidate
        return CheckResult(True, str(context.study.splits.held_out.items[:3]))

    wrapper = type(core.held_out_used_once(tmp_path))
    study = _make_study(preflight=(wrapper("custom", read_held_out),))
    result = run_study(study, tmp_path / "run")

    assert result.verdict is Verdict.INADMISSIBLE
    assert "Gauntlet no longer hands the Study to evaluators or checks" in result.summary


def test_fingerprinted_split_check_still_runs(tmp_path: Path) -> None:
    check = PreflightCheck("splits", FingerprintedCheck(core.split_disjointness, {"v": 1}))
    result = run_study(_make_study(preflight=(check,)), tmp_path)

    assert result.verdict is Verdict.CONFIRMED


def test_evaluator_study_access_explains_how_to_migrate(tmp_path: Path) -> None:
    def evaluate(candidate: object, context: RunContext) -> dict[str, float]:
        """Use the old context API to name the score."""
        del candidate
        return {context.study.claim.metric: 0.5}

    study = replace(_make_study(), evaluator=evaluate)
    pilot = str(study.check())
    result = run_study(study, tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    for text in (pilot, result.summary):
        assert "Gauntlet no longer hands the Study to evaluators or checks" in text
        assert all(term in text for term in ("context.split", "context.rung", "context.arm", "close over"))


def test_failing_sft_check_stops_the_rung_before_any_run(tmp_path: Path) -> None:
    bad = sft.chat_template_matches_inference(_bad_sft_adapter(), {"id": "batch"})
    study = _make_study(preflight=(bad,))

    result = run_study(study, tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    failed = [event for event in ledger.events("preflight") if not event["payload"]["passed"]]
    assert len(failed) == 1
    assert failed[0]["payload"]["check"] == "sft: chat template"
    assert "differs" in failed[0]["payload"]["detail"]
    assert ledger.events("run") == []


def test_failing_core_check_stops_the_study_before_runs(tmp_path: Path) -> None:
    study = _make_study()
    harness = tmp_path / "harness.py"
    harness.write_text("print('harness')\n", encoding="utf-8")
    checks = core.core_pack(
        harness_path=harness,
        expected_hash=core.file_sha256(harness),
        evaluator=study.evaluator,
    )
    study = replace(study, preflight=checks)
    harness.write_text("print('changed')\n", encoding="utf-8")

    result = run_study(study, tmp_path / "run")

    assert result.verdict is Verdict.INADMISSIBLE
    ledger = Ledger.open(tmp_path / "run" / "ledger.jsonl")
    failed = [event for event in ledger.events("preflight") if not event["payload"]["passed"]]
    assert len(failed) == 1
    assert failed[0]["payload"]["check"] == "core: evaluation harness unchanged"
    assert ledger.events("run") == []
