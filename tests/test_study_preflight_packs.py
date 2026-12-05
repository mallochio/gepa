"""Tests for the core and SFT preflight packs."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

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
from gepa.oa.study.gates import EffectType
from gepa.oa.study.preflight import core, sft
from gepa.oa.study.simulation import default_ladder, effect_for_sd_ratio

SEARCH_ITEMS = (
    {"id": "s0", "cluster": "a"},
    {"id": "s1", "cluster": "b"},
)
CONFIRM_ITEMS = (
    {"id": "c0", "cluster": "a"},
    {"id": "c1", "cluster": "b"},
)


class StubSFTProbe:
    def loss(self, batch: object, *, mask: str) -> float:
        del batch
        return {"all": 0.7, "response": 0.7, "prompt": 0.0}[mask]

    def chat_prompt(self, batch: object) -> str:
        del batch
        return "chat"

    def inference_prompt(self, batch: object) -> str:
        del batch
        return "chat"

    def overfits_one_batch(self, batch: object, *, steps: int, target_loss: float) -> bool:
        del batch, steps, target_loss
        return True

    def trainable_parameters(self) -> set[str]:
        return {"adapter"}

    def gradient_parameters(self) -> set[str]:
        return {"adapter"}

    def gradients_finite(self, *, steps: int) -> bool:
        del steps
        return True

    def resume_matches(self) -> bool:
        return True


class BadSFTProbe(StubSFTProbe):
    def loss(self, batch: object, *, mask: str) -> float:
        del batch
        return {"all": 0.7, "response": 0.8, "prompt": 0.2}[mask]

    def chat_prompt(self, batch: object) -> str:
        del batch
        return "train-only"

    def overfits_one_batch(self, batch: object, *, steps: int, target_loss: float) -> bool:
        del batch, steps, target_loss
        return False

    def gradient_parameters(self) -> set[str]:
        return {"adapter", "frozen_head"}

    def gradients_finite(self, *, steps: int) -> bool:
        del steps
        return False

    def resume_matches(self) -> bool:
        return False


def _make_study(*, preflight: tuple = ()) -> Study:
    effect = effect_for_sd_ratio(0.25, EffectType.CONSTANT, magnitude=0.2)
    return Study(
        name="preflight-study",
        hypothesis="The treatment improves score.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=SyntheticArmEvaluator(effect),
        splits=Splits(
            search=Split("search", SEARCH_ITEMS, cluster_key="id"),
            confirm=Split("confirm", CONFIRM_ITEMS, cluster_key="id"),
        ),
        preflight=preflight,
        ladder=Ladder(rungs=default_ladder(), budget=102.0),
        claim=Claim(
            metric="score",
            direction="higher",
            min_effect=0.1,
            prior_sd=0.025,
            guards=(Guard("quality", 0.01),),
            bootstrap_resamples=100,
        ),
    )


def _context(study: Study) -> RunContext:
    rung = study.ladder.rungs[0]
    return RunContext(
        rung=rung,
        arm=study.baseline,
        seed=0,
        split=study.splits.search,
        study=study,
    )


def test_core_pack_checks_harness_replay_and_splits(tmp_path: Path) -> None:
    study = _make_study()
    context = _context(study)
    harness = tmp_path / "harness.py"
    harness.write_text("print('harness')\n", encoding="utf-8")
    digest = core.file_sha256(harness)

    harness_check = core.evaluation_harness_unchanged(harness, digest)
    assert harness_check.run("candidate", context).passed
    harness.write_text("print('changed')\n", encoding="utf-8")
    assert not harness_check.run("candidate", context).passed

    replay = core.deterministic_replay(study.evaluator)
    assert replay.run("candidate", context).passed

    calls = 0

    def flaky(candidate: object, run_context: RunContext) -> EvaluationResult:
        del candidate, run_context
        nonlocal calls
        calls += 1
        return EvaluationResult(metrics={"score": float(calls)}, info={})

    assert not core.deterministic_replay(flaky).run("candidate", context).passed

    split_check = core.split_disjointness_check()
    assert split_check.run("candidate", context).passed

    overlapping = replace(
        study,
        splits=Splits(
            search=Split("search", SEARCH_ITEMS, cluster_key="id"),
            confirm=Split("confirm", SEARCH_ITEMS, cluster_key="id"),
        ),
    )
    assert not split_check.run("candidate", _context(overlapping)).passed


def test_sft_pack_checks_six_training_properties() -> None:
    study = _make_study()
    context = _context(study)
    probe = StubSFTProbe()
    checks = sft.sft_pack(probe, {"id": "batch"})

    assert len(checks) == 6
    assert all(check.run("candidate", context).passed for check in checks)

    bad = BadSFTProbe()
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
    sft_checks = sft.sft_pack(StubSFTProbe(), {"id": "batch"})
    study = replace(study, preflight=(*core_checks, *sft_checks))

    result = run_study(study, tmp_path / "run")

    assert result.verdict is Verdict.CONFIRMED
    ledger = Ledger.open(tmp_path / "run" / "ledger.jsonl")
    preflight = ledger.events("preflight")
    assert preflight
    assert all(event["payload"]["passed"] for event in preflight)
    assert {event["payload"]["check"] for event in preflight} == {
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


def test_failing_sft_check_stops_the_rung_before_any_run(tmp_path: Path) -> None:
    bad = sft.chat_template_matches_inference(BadSFTProbe(), {"id": "batch"})
    study = _make_study(preflight=(bad,))

    result = run_study(study, tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    failed = [event for event in ledger.events("preflight") if not event["payload"]["passed"]]
    assert len(failed) == 1
    assert failed[0]["payload"]["check"] == "sft: chat template"
    assert "differs" in failed[0]["payload"]["detail"]
    assert ledger.events("run") == []
