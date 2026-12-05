"""Tests for adaptive seed extensions and the constant-effect path."""

from __future__ import annotations

from pathlib import Path

import pytest

from gepa.oa.study import (
    Arm,
    Claim,
    Ladder,
    Ledger,
    Rung,
    Split,
    Splits,
    RunContext,
    Study,
    Verdict,
    check_study,
    run_study,
)
from gepa.oa.study.trend_simulation import run_grid


def _growth(candidate: str, context: RunContext) -> dict[str, float]:
    if candidate == "baseline":
        return {"score": 0.0}
    return {"score": 0.1 * (context.rung.scale / 4.0) ** 0.5}


def _constant(candidate: str, context: RunContext) -> dict[str, float]:
    del context
    return {"score": 0.0 if candidate == "baseline" else 0.2}


def _splits() -> Splits:
    return Splits(Split("dev", tuple(range(10))), Split("held-out", tuple(range(10, 20))))


def _extension_study() -> Study:
    return Study(
        name="extension",
        hypothesis="The effect grows with compute.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=_growth,
        splits=_splits(),
        claim=Claim(metric="score", smallest_effect=0.1, expected_seed_sd=0.045),
        ladder=Ladder(
            rungs=(
                Rung("screen", 1.0, 16, 2, 1.0, "screen", 8),
                Rung("scale", 2.0, 16, 2, 2.0, "scale", 4),
                Rung("confirm", 4.0, 16, 2, 4.0, "confirm"),
            ),
            effect_over_compute="grows",
            budget=20.0,
        ),
    )


def _constant_study() -> Study:
    return Study(
        name="constant",
        hypothesis="The treatment improves the score.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=_constant,
        splits=_splits(),
        claim=Claim(metric="score", smallest_effect=0.1, expected_seed_sd=0.02),
        ladder=Ladder(
            rungs=(
                Rung("screen", 1.0, 16, 4, 1.0, "screen"),
                Rung("confirm", 2.0, 16, 4, 2.0, "confirm"),
            ),
            budget=3.0,
        ),
    )


def _actions(ledger: Ledger) -> list[str]:
    return [str(record["payload"].get("action")) for record in ledger.events("gate")]


def test_runner_extends_to_the_seed_cap_and_check_bounds_the_run(tmp_path: Path) -> None:
    study = _extension_study()
    result = run_study(study, tmp_path)
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    worst_evaluations = 2 * sum(rung.cap for rung in study.ladder.rungs)
    worst_cost = sum(rung.full_cost for rung in study.ladder.rungs)

    assert result.verdict is Verdict.CONFIRMED
    assert len(ledger.run_records()) == 16
    assert len(ledger.run_records()) <= worst_evaluations
    assert ledger.spent_budget() == pytest.approx(9.0)
    assert ledger.spent_budget() <= worst_cost
    assert "extend" in _actions(ledger)
    scale_seeds = [
        record["payload"].get("seeds_run")
        for record in ledger.events("gate")
        if record["payload"].get("rung") == "scale"
    ]
    assert scale_seeds == [2, 4]
    text = str(check_study(study, pilot=False))
    assert "worst case   28 evaluations, cost 12" in text
    assert "2->8 seeds" in text


def test_constant_runner_path_is_unchanged(tmp_path: Path) -> None:
    result = run_study(_constant_study(), tmp_path)
    ledger = Ledger.open(tmp_path / "ledger.jsonl")

    assert result.verdict is Verdict.CONFIRMED
    assert len(ledger.run_records()) == 16
    assert ledger.spent_budget() == pytest.approx(3.0)
    assert _actions(ledger) == ["promote", "confirm"]
    assert "extensions" not in str(check_study(_constant_study(), pilot=False))


def test_resume_after_an_extend_record_finishes_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = Ledger.append
    state = {"crashed": False}

    def crashing(self: Ledger, event: str, payload: dict[str, object] | None = None) -> dict[str, object]:
        record = original(self, event, payload)
        if not state["crashed"] and event == "gate" and (payload or {}).get("action") == "extend":
            state["crashed"] = True
            raise RuntimeError("injected crash after extend")
        return record

    monkeypatch.setattr(Ledger, "append", crashing)
    with pytest.raises(RuntimeError, match="injected crash"):
        run_study(_extension_study(), tmp_path)
    monkeypatch.setattr(Ledger, "append", original)
    result = run_study(_extension_study(), tmp_path)
    ledger = Ledger.open(tmp_path / "ledger.jsonl")

    assert state["crashed"] is True
    assert result.verdict is Verdict.CONFIRMED
    assert len(ledger.run_records()) == 16
    assert ledger.spent_budget() == pytest.approx(9.0)


def test_trend_simulation_reports_the_expected_directions() -> None:
    rows = run_grid(reps=100, seed=3, sd_ratios=(0.25, 0.5))
    by_key = {(row.truth, row.sd_ratio): row for row in rows}

    assert len(rows) == 8
    assert by_key[("grows", 0.25)].confirmed.estimate > 0.8
    assert by_key[("shrinks", 0.25)].trend_killed.estimate > 0.5
    assert by_key[("flat", 0.25)].trend_killed.estimate < 0.1
    assert by_key[("null", 0.25)].confirmed.estimate <= 0.05
    for row in rows:
        for rate in (row.confirmed, row.reached, row.trend_killed, row.killed, row.unaffordable, row.conditional):
            assert rate.mc_low <= rate.estimate + 1e-12
            assert rate.estimate <= rate.mc_high + 1e-12
