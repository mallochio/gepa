"""A made-up paradigm proves the preflight interface is not tied to a pack."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gepa.oa.study import (
    Arm,
    Claim,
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
from gepa.oa.study.preflight import CheckResult, HookAdapter, PreflightCheck, sft
from gepa.oa.study.simulation import default_ladder, effect_for_sd_ratio

SEARCH_ITEMS = ({"id": "s0"}, {"id": "s1"})
CONFIRM_ITEMS = ({"id": "c0"}, {"id": "c1"})


def _make_study(*, preflight: tuple = ()) -> Study:
    effect = effect_for_sd_ratio(0.25, EffectType.CONSTANT, magnitude=0.2)
    return Study(
        name="flexible-preflight",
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


def _orbit_adapter() -> HookAdapter:
    """A made-up orbital-state paradigm with no built-in pack."""

    return HookAdapter(
        {
            "start": lambda: 1.0,
            "step": lambda phase: (phase * 2.0) % 7.0,
            "coherence": lambda phase: 0.75 if phase > 0.0 else 0.0,
        }
    )


def _orbit_check(adapter: HookAdapter, threshold: float) -> PreflightCheck:
    def check(candidate: Any, context: RunContext) -> CheckResult:
        del candidate, context
        phase = adapter.call("step", adapter.call("start"))
        coherence = adapter.call("coherence", phase)
        return CheckResult(coherence >= threshold, f"orbit coherence {coherence:.2f}")

    return PreflightCheck("custom: orbit coherence", check)


def _sft_adapter() -> HookAdapter:
    return HookAdapter(
        {
            "loss": lambda batch, mask: 0.7 if mask != "prompt" else 0.0,
            "chat_prompt": lambda batch: "chat",
            "inference_prompt": lambda batch: "chat",
            "overfit_one_batch": lambda batch, steps, target_loss: True,
            "trainable_parameters": lambda: {"adapter"},
            "gradient_parameters": lambda: {"adapter"},
            "gradients_finite": lambda steps: True,
            "resume_matches": lambda: True,
        }
    )


def test_custom_paradigm_check_passes_and_fails_end_to_end(tmp_path: Path) -> None:
    passing = _make_study(preflight=(_orbit_check(_orbit_adapter(), 0.5),))
    pass_result = run_study(passing, tmp_path / "pass")
    assert pass_result.verdict is Verdict.CONFIRMED
    pass_ledger = Ledger.open(tmp_path / "pass" / "ledger.jsonl")
    assert all(event["payload"]["passed"] for event in pass_ledger.events("preflight"))

    failing = _make_study(preflight=(_orbit_check(_orbit_adapter(), 0.9),))
    fail_result = run_study(failing, tmp_path / "fail")
    assert fail_result.verdict is Verdict.INADMISSIBLE
    fail_ledger = Ledger.open(tmp_path / "fail" / "ledger.jsonl")
    failed = [event for event in fail_ledger.events("preflight") if not event["payload"]["passed"]]
    assert len(failed) == 1
    assert failed[0]["payload"]["check"] == "custom: orbit coherence"
    assert fail_ledger.events("run") == []


def test_pack_and_custom_check_compose_in_one_study(tmp_path: Path) -> None:
    checks = (*sft.sft_pack(_sft_adapter(), {"id": "batch"}), _orbit_check(_orbit_adapter(), 0.5))
    study = _make_study(preflight=checks)

    result = run_study(study, tmp_path)

    assert result.verdict is Verdict.CONFIRMED
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    names = {event["payload"]["check"] for event in ledger.events("preflight")}
    assert "custom: orbit coherence" in names
    assert "sft: response-token loss" in names
    assert all(event["payload"]["passed"] for event in ledger.events("preflight"))
