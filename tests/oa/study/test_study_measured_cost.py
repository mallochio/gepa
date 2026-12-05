"""Tests for charging a rung's measured cost when runs report one."""

from __future__ import annotations

from pathlib import Path

from gepa.oa.study import (
    Arm,
    Claim,
    EvaluationResult,
    Ladder,
    Ledger,
    RunContext,
    Rung,
    Split,
    Splits,
    Study,
    Verdict,
    run_study,
)


def _splits() -> Splits:
    """Return a small disjoint pair of splits."""
    return Splits(dev=Split("dev", tuple(range(8))), held_out=Split("held-out", tuple(range(8, 16))))


def _study(cost_per_run: float | None) -> Study:
    """Return a two-rung study whose evaluator reports a measured cost."""

    def evaluator(candidate: str, context: RunContext) -> EvaluationResult:
        base = 0.0 if candidate == "baseline" else 0.01 * (context.seed + 1)
        info = {} if cost_per_run is None else {"cost": cost_per_run}
        return EvaluationResult(metrics={"score": base}, info=info)

    return Study(
        name="measured-cost",
        hypothesis="The treatment changes the score.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=evaluator,
        splits=_splits(),
        claim=Claim(metric="score", smallest_effect=0.1, expected_seed_sd=0.01),
        ladder=Ladder(
            rungs=(
                Rung("screen", 1.0, 8, 2, 10.0, "screen"),
                Rung("confirm", 2.0, 8, 2, 10.0, "confirm"),
            ),
            budget=100.0,
        ),
    )


def test_measured_cost_replaces_the_declared_rung_cost(tmp_path: Path) -> None:
    result = run_study(_study(3.0), tmp_path)
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    gate = ledger.events("gate")[0]["payload"]

    assert result.verdict is Verdict.KILLED
    assert gate["cost"] == 12.0
    assert gate["cost_total"] == 12.0
    assert ledger.spent_budget() == 12.0


def test_declared_cost_remains_the_fallback(tmp_path: Path) -> None:
    result = run_study(_study(None), tmp_path)
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    gate = ledger.events("gate")[0]["payload"]

    assert result.verdict is Verdict.KILLED
    assert gate["cost"] == 10.0
    assert ledger.spent_budget() == 10.0
