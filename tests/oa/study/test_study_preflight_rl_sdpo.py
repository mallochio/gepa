"""Tests for the RL and SDPO preflight packs."""

from __future__ import annotations

from pathlib import Path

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
from gepa.oa.study.preflight import HookAdapter, rl, sdpo
from gepa.oa.study.simulation import default_ladder, effect_for_sd_ratio

SEARCH_ITEMS = ({"id": "s0"}, {"id": "s1"})
CONFIRM_ITEMS = ({"id": "c0"}, {"id": "c1"})


def _rl_adapter(**overrides: object) -> HookAdapter:
    hooks = {
        "reward": lambda prompt, output: 0.0 if output == "" else 1.0,
        "kl_at_step": lambda step: 0.0,
        "logprob_gap": lambda: 0.0,
        "group_rewards": lambda: [1.0, 0.0],
    }
    hooks.update(overrides)
    return HookAdapter(hooks)


def _bad_rl_adapter() -> HookAdapter:
    return _rl_adapter(
        reward=lambda prompt, output: 1.0,
        kl_at_step=lambda step: 0.3,
        logprob_gap=lambda: 0.4,
        group_rewards=lambda: [1.0, 1.0],
    )


def _sdpo_adapter(**overrides: object) -> HookAdapter:
    hooks = {
        "teacher_score": lambda dev_batch: 0.8,
        "student_score": lambda dev_batch: 0.5,
        "student_input": lambda example: "question",
        "privileged_feedback": lambda example: "hidden rationale",
    }
    hooks.update(overrides)
    return HookAdapter(hooks)


def _bad_sdpo_adapter() -> HookAdapter:
    return _sdpo_adapter(
        teacher_score=lambda dev_batch: 0.4,
        student_input=lambda example: "question hidden rationale",
    )


def _make_study(*, preflight: tuple = ()) -> Study:
    effect = effect_for_sd_ratio(0.25, EffectType.CONSTANT, magnitude=0.2)
    return Study(
        name="rl-sdpo-preflight",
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
    return RunContext(
        rung=study.ladder.rungs[0],
        arm=study.baseline,
        seed=0,
        split=study.splits.search,
        study=study,
    )


def test_rl_pack_checks_rewards_kl_logprobs_and_variance() -> None:
    study = _make_study()
    context = _context(study)
    cases = (
        rl.RewardCase("normal", "prompt", "good", 1.0),
        rl.RewardCase("adversarial-empty", "prompt", "", 0.0, adversarial=True),
    )

    good = rl.rl_pack(_rl_adapter(), cases)
    assert all(check.run("candidate", context).passed for check in good)
    assert {check.name for check in good} == {
        "rl: reward unit tests",
        "rl: KL zero at step 0",
        "rl: trainer and rollout logprobs",
        "rl: group rewards vary",
    }

    bad = {check.name: check.run("candidate", context) for check in rl.rl_pack(_bad_rl_adapter(), cases)}
    assert all(not result.passed for result in bad.values())
    assert "adversarial-empty" in bad["rl: reward unit tests"].detail
    assert "KL at step 0" in bad["rl: KL zero at step 0"].detail
    assert "logprob gap" in bad["rl: trainer and rollout logprobs"].detail
    assert "all" in bad["rl: group rewards vary"].detail


def test_sdpo_pack_checks_teacher_gain_and_feedback_isolation() -> None:
    study = _make_study()
    context = _context(study)

    good = sdpo.sdpo_pack(_sdpo_adapter(), {"batch": "dev"}, {"id": "eval"})
    assert all(check.run("candidate", context).passed for check in good)
    assert {check.name for check in good} == {
        "sdpo: self-teacher beats student",
        "sdpo: privileged feedback absent",
    }

    bad = {
        check.name: check.run("candidate", context)
        for check in sdpo.sdpo_pack(_bad_sdpo_adapter(), {"batch": "dev"}, {"id": "eval"})
    }
    assert all(not result.passed for result in bad.values())
    assert "did not beat" in bad["sdpo: self-teacher beats student"].detail
    assert "appears in the student input" in bad["sdpo: privileged feedback absent"].detail


def test_rl_pack_study_passes_and_fails_end_to_end(tmp_path: Path) -> None:
    cases = (
        rl.RewardCase("normal", "prompt", "good", 1.0),
        rl.RewardCase("adversarial-empty", "prompt", "", 0.0, adversarial=True),
    )
    passing = _make_study(preflight=rl.rl_pack(_rl_adapter(), cases))
    pass_result = run_study(passing, tmp_path / "pass")
    assert pass_result.verdict is Verdict.CONFIRMED
    pass_ledger = Ledger.open(tmp_path / "pass" / "ledger.jsonl")
    assert all(event["payload"]["passed"] for event in pass_ledger.events("preflight"))

    failing = _make_study(preflight=rl.rl_pack(_bad_rl_adapter(), cases))
    fail_result = run_study(failing, tmp_path / "fail")
    assert fail_result.verdict is Verdict.INADMISSIBLE
    fail_ledger = Ledger.open(tmp_path / "fail" / "ledger.jsonl")
    failed = [event for event in fail_ledger.events("preflight") if not event["payload"]["passed"]]
    assert failed
    assert failed[0]["payload"]["check"] == "rl: reward unit tests"
    assert fail_ledger.events("run") == []


def test_sdpo_pack_study_passes_and_fails_end_to_end(tmp_path: Path) -> None:
    passing = _make_study(preflight=sdpo.sdpo_pack(_sdpo_adapter(), {"batch": "dev"}, {"id": "eval"}))
    pass_result = run_study(passing, tmp_path / "pass")
    assert pass_result.verdict is Verdict.CONFIRMED
    pass_ledger = Ledger.open(tmp_path / "pass" / "ledger.jsonl")
    assert all(event["payload"]["passed"] for event in pass_ledger.events("preflight"))

    failing = _make_study(preflight=sdpo.sdpo_pack(_bad_sdpo_adapter(), {"batch": "dev"}, {"id": "eval"}))
    fail_result = run_study(failing, tmp_path / "fail")
    assert fail_result.verdict is Verdict.INADMISSIBLE
    fail_ledger = Ledger.open(tmp_path / "fail" / "ledger.jsonl")
    failed = [event for event in fail_ledger.events("preflight") if not event["payload"]["passed"]]
    assert failed
    assert failed[0]["payload"]["check"] == "sdpo: self-teacher beats student"
    assert fail_ledger.events("run") == []
