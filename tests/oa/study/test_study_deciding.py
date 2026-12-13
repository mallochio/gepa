"""The code that decides from counted runs ends every study with a verdict, and reads cost and items safely."""

from __future__ import annotations

import ast
import errno
import inspect
import os
import statistics
from pathlib import Path

import pytest

from gepa.oa.study import (
    Arm,
    Claim,
    EvaluationResult,
    GauntletInternalError,
    Ledger,
    RunContext,
    Split,
    Splits,
    Study,
    Verdict,
    confirm,
    ladder,
    run_study,
    runner,
    screen,
    verdict,
)
from gepa.oa.study.item_interval import seed_item_interval

DECIDING = {"_apply_gate", "_budget_stop", "_power_stop", "extend_target", "terminal_gate"}
FAULTS = {
    "power stop before confirm": ("gepa.oa.study.runner._power_stop", 0),
    "confirm gate": ("gepa.oa.study.rung_gate._confirm_result", 1),
    "verdict summary": ("gepa.oa.study.verdict.format_summary", 1),
}


def _study(evaluator: object, claim: Claim, name: str = "deciding") -> Study:
    """Return the reviewer's study shape: six seeds, a screen and a confirm rung, 24 items per split."""
    return Study(
        name,
        "Treatment raises the score",
        Arm("base", None),
        Arm("treat", 1),
        evaluator,
        Splits(Split("dev", tuple(range(24))), Split("held-out", tuple(range(24, 48)))),
        claim,
        ladder(screen(1), confirm(2), seeds=6, items=24),
    )


def _diverging(candidate: object, context: RunContext) -> dict[str, float]:
    """Score 0.8 for the treatment and 0.5 for the baseline, except one screen seed whose loss blew up to 50."""
    if context.arm.name == "treat" and context.rung.role != "confirm" and context.seed == 0:
        return {"score": 50.0}
    return {"score": 0.8 if context.arm.name == "treat" else 0.5}


def test_a_diverging_seed_that_needs_more_seeds_than_any_plan_ends_unaffordable(tmp_path: Path) -> None:
    result = run_study(_study(_diverging, Claim(expected_seed_sd=0.003, smallest_effect=0.01)), tmp_path)

    assert result.verdict is Verdict.UNAFFORDABLE
    assert result.reason.startswith("power check needs more than 10,000,000 seeds, because the seed SD ")
    assert result.reason.endswith("times the smallest effect 0.01, cap is 6")
    assert Ledger.open(tmp_path / "ledger.jsonl").sealed_open_count() == 0


def _score(candidate: object, context: RunContext) -> EvaluationResult:
    """Score 0.8 for the treatment and 0.5 for the baseline, with a measured cost of 1.0."""
    return EvaluationResult({"score": 0.8 if context.arm.name == "treat" else 0.5}, {"cost": 1.0})


def _costed(cost: object) -> object:
    """Return an evaluator that reports ``cost`` for every confirm run and 1.0 for every screen run."""

    def evaluate(candidate: object, context: RunContext) -> EvaluationResult:
        score = 0.8 if context.arm.name == "treat" else 0.5
        return EvaluationResult({"score": score}, {"cost": cost if context.rung.role == "confirm" else 1.0})

    return evaluate


@pytest.mark.parametrize("cost", [1e308, 10**500, -1.0, float("nan"), float("inf"), "not measured", True], ids=repr)
def test_a_measured_cost_the_gate_cannot_charge_is_a_crashed_run(tmp_path: Path, cost: object) -> None:
    result = run_study(_study(_costed(cost), Claim(expected_seed_sd=0.001, smallest_effect=0.005)), tmp_path)

    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    assert result.verdict is Verdict.INADMISSIBLE
    assert "info['cost'] is " in result.reason
    assert (ledger.sealed_open_count(), len(ledger.events("verdict"))) == (1, 1)


@pytest.mark.parametrize("cost", [None, 1e50], ids=repr)
def test_a_cost_of_none_or_at_the_limit_lets_the_study_stand(tmp_path: Path, cost: object) -> None:
    result = run_study(_study(_costed(cost), Claim(expected_seed_sd=0.001, smallest_effect=0.005)), tmp_path)

    assert result.verdict is Verdict.CONFIRMED


def _tiny(factor: float) -> object:
    """Return per-item scores whose differences are 0.01 +/- 0.1, multiplied by ``factor`` on the held-out split."""

    def evaluate(candidate: object, context: RunContext) -> EvaluationResult:
        scale = factor if context.rung.role == "confirm" else 1.0
        treated = context.arm.name == "treat"
        scores = {
            str(item): scale * ((0.16 + (-1 if item % 2 else 1) * 0.1) if treated else 0.15)
            for item in context.split.items
        }
        return EvaluationResult({"score": statistics.fmean(scores.values())}, {"item_scores": scores})

    return evaluate


def test_tiny_item_scores_give_the_same_verdict_as_their_unscaled_control(tmp_path: Path) -> None:
    claim = Claim(expected_seed_sd=0.001, smallest_effect=0.005, covers="seeds_and_items")
    control = run_study(_study(_tiny(1.0), claim), tmp_path / "control")
    tiny = run_study(_study(_tiny(1e-170), claim), tmp_path / "tiny")

    assert control.verdict is Verdict.INCONCLUSIVE
    assert tiny.verdict is Verdict.INCONCLUSIVE


def test_the_item_interval_scales_with_the_scores_and_never_shrinks_to_a_point() -> None:
    rows = [[0.3, -0.1, 0.2, 0.05], [0.1, 0.0, 0.4, -0.2], [0.2, 0.1, 0.1, 0.0]]
    unit = seed_item_interval(rows)
    tiny = seed_item_interval([[1e-200 * value for value in row] for row in rows])
    balanced = seed_item_interval([[2.0, 0.0], [0.0, 2.0]])

    assert unit is not None and tiny is not None and balanced is not None
    assert tiny.ci_low == pytest.approx(1e-200 * unit.ci_low, rel=1e-12)
    assert tiny.ci_high == pytest.approx(1e-200 * unit.ci_high, rel=1e-12)
    assert balanced.ci_low < 0.0 < balanced.ci_high


def test_a_failed_campaign_write_of_the_verdict_is_repaired_by_the_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = _study(_costed(1.0), Claim(expected_seed_sd=0.001, smallest_effect=0.005))
    clean = run_study(study, campaign=tmp_path / "clean")
    entries = Ledger.open(tmp_path / "clean" / "campaign.jsonl").entries
    verdict_at = next(e["seq"] for e in entries if e["event"] == "record" and e["payload"]["event"] == "verdict")
    fsync, writes = os.fsync, []

    def failing(fd: int) -> None:
        writes.extend([fd] if os.readlink(f"/proc/self/fd/{fd}").endswith("campaign.jsonl") else [])
        if len(writes) == verdict_at and os.readlink(f"/proc/self/fd/{fd}").endswith("campaign.jsonl"):
            raise OSError(errno.ENOSPC, "injected")
        fsync(fd)

    with monkeypatch.context() as patch, pytest.raises(OSError, match="rerunning the same command"):
        patch.setattr(os, "fsync", failing)
        run_study(study, campaign=tmp_path / "failed")
    resumed = run_study(study, campaign=tmp_path / "failed")

    assert (resumed.verdict, resumed.reason) == (clean.verdict, clean.reason)
    assert resumed.ledger_path.read_bytes() == clean.ledger_path.read_bytes()
    assert (tmp_path / "failed" / "campaign.jsonl").read_bytes() == (tmp_path / "clean" / "campaign.jsonl").read_bytes()


def _broken(target: str) -> object:
    """Return a stand-in for ``target`` that raises; the power stop raises only before the confirm rung opens."""
    module, name = target.rsplit(".", 1)
    original = getattr(__import__(module, fromlist=[name]), name)

    def broken(study: object, ledger: Ledger, *args: object, **kwargs: object) -> object:
        if name != "_power_stop" or (ledger.sealed_open_count() == 0 and getattr(args[0], "role", "") == "confirm"):
            raise ZeroDivisionError("injected")
        return original(study, ledger, *args, **kwargs)

    return broken


@pytest.mark.parametrize(("target", "opened"), FAULTS.values(), ids=FAULTS.keys())
@pytest.mark.parametrize("in_campaign", [False, True], ids=["run directory", "campaign"])
def test_an_error_in_deciding_records_nothing_and_a_rerun_finishes_the_same_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str, opened: int, in_campaign: bool
) -> None:
    held_out: list[tuple[str, int]] = []

    def counted(candidate: object, context: RunContext) -> EvaluationResult:
        held_out.extend([(context.arm.name, context.seed)] if context.split.name == "held-out" else [])
        return _score(candidate, context)

    def run(where: Path):
        study = _study(counted, Claim(expected_seed_sd=0.001, smallest_effect=0.005))
        return run_study(study, None if in_campaign else where, campaign=where if in_campaign else None)

    clean = run(tmp_path / "clean")
    clean_calls = sorted(held_out)
    held_out.clear()
    with monkeypatch.context() as patch, pytest.raises(GauntletInternalError) as raised:
        patch.setattr(target, _broken(target))
        run(tmp_path / "failed")
    resumed = run(tmp_path / "failed")
    ledger = Ledger.open(resumed.ledger_path)

    message = str(raised.value)
    assert "ZeroDivisionError: injected" in message and "error inside Gauntlet, not in your evaluator" in message
    assert ("already open" if opened else "has not been opened") in message and "rerun the same command" in message
    assert (resumed.verdict, resumed.reason) == (clean.verdict, clean.reason)
    assert resumed.ledger_path.read_bytes() == clean.ledger_path.read_bytes()
    assert (ledger.sealed_open_count(), len(ledger.events("verdict"))) == (1, 1)
    assert sorted(held_out) == clean_calls


def test_every_deciding_step_in_the_runner_and_the_verdict_runs_inside_decide() -> None:
    """Fail when a gate, stop, or verdict step is called outside ``decide``; wrap the new step, then update this."""
    module = ast.parse(inspect.getsource(runner))
    guarded = {
        id(node)
        for call in ast.walk(module)
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "decide"
        for node in ast.walk(call)
    }
    used = [node for node in ast.walk(module) if isinstance(node, ast.Name) and node.id in DECIDING]
    record = next(
        node
        for node in ast.parse(inspect.getsource(verdict)).body
        if isinstance(node, ast.FunctionDef) and node.name == "_record_verdict"
    )

    assert {node.id for node in used} == DECIDING
    assert all(id(node) in guarded for node in used), [node.id for node in used if id(node) not in guarded]
    expected = "return decide(ledger, 'recording the verdict', lambda: _write_verdict(study, ledger, verdict, reason))"
    assert [ast.dump(statement) for statement in record.body[1:]] == [ast.dump(ast.parse(expected).body[0])]
