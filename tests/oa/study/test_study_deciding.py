"""The code that decides from counted runs ends every study with a verdict, and reads cost and items safely."""

from __future__ import annotations

import errno
import os
import statistics
from pathlib import Path

import pytest

from gepa.oa.study import (
    Arm,
    Claim,
    EvaluationResult,
    Ledger,
    RunContext,
    Split,
    Splits,
    Study,
    Verdict,
    confirm,
    ladder,
    run_study,
    screen,
)
from gepa.oa.study.item_interval import seed_item_interval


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


def _costed(cost: object) -> object:
    """Return an evaluator that reports ``cost`` for every confirm run and 1.0 for every screen run."""

    def evaluate(candidate: object, context: RunContext) -> EvaluationResult:
        score = 0.8 if context.arm.name == "treat" else 0.5
        return EvaluationResult({"score": score}, {"cost": cost if context.rung.role == "confirm" else 1.0})

    return evaluate


@pytest.mark.parametrize("cost", [1e308, 10**500, -1.0, float("nan"), float("inf")], ids=repr)
def test_a_measured_cost_the_gate_cannot_charge_is_a_crashed_run(tmp_path: Path, cost: object) -> None:
    result = run_study(_study(_costed(cost), Claim(expected_seed_sd=0.001, smallest_effect=0.005)), tmp_path)

    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    assert result.verdict is Verdict.INADMISSIBLE
    assert "info['cost'] is " in result.reason
    assert (ledger.sealed_open_count(), len(ledger.events("verdict"))) == (1, 1)


@pytest.mark.parametrize("cost", ["not measured", None, 1e50], ids=repr)
def test_a_cost_that_is_not_a_number_or_is_at_the_limit_lets_the_study_stand(tmp_path: Path, cost: object) -> None:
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
