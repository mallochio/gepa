"""Tests for adaptive seed extensions and the constant-effect path."""

from __future__ import annotations

from collections.abc import Callable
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
from gepa.oa.study.trend_simulation import TrendConfig, run_grid, run_row


_GROWTH_OFFSETS = (0.002, -0.002, 0.001, -0.001, 0.002, -0.002, 0.001, -0.001, 0.002, -0.002, 0.001, -0.001)


def _growth(candidate: str, context: RunContext) -> dict[str, float]:
    if candidate == "baseline":
        return {"score": 0.0}
    effect = 0.1 * (context.rung.scale / 4.0) ** 0.5
    return {"score": effect + _GROWTH_OFFSETS[context.seed % len(_GROWTH_OFFSETS)]}


def _constant(candidate: str, context: RunContext) -> dict[str, float]:
    del context
    return {"score": 0.0 if candidate == "baseline" else 0.2}


def _splits() -> Splits:
    return Splits(Split("dev", tuple(range(10))), Split("held-out", tuple(range(10, 20))))


def _grows_study(evaluator: Callable[[str, RunContext], dict[str, float]], name: str = "extension") -> Study:
    return Study(
        name=name,
        hypothesis="The effect grows with compute.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=evaluator,
        splits=_splits(),
        claim=Claim(metric="score", smallest_effect=0.1, expected_seed_sd=0.05),
        ladder=Ladder(
            rungs=(
                Rung("screen", 1.0, 48, 4, 1.0, "screen", 12),
                Rung("scale", 2.0, 48, 4, 2.0, "scale", 8),
                Rung("confirm", 4.0, 48, 4, 4.0, "confirm"),
            ),
            effect_over_compute="grows",
            budget=20.0,
        ),
    )


def _extension_study() -> Study:
    return _grows_study(_growth)


def _flat(candidate: str, context: RunContext) -> dict[str, float]:
    if candidate == "baseline":
        return {"score": 0.0}
    return {"score": 0.1 + _GROWTH_OFFSETS[context.seed % len(_GROWTH_OFFSETS)]}


def _flat_with_held_out(effect: float) -> Callable[[str, RunContext], dict[str, float]]:
    """Return a truth that is flat at 0.1 on the development split and ``effect`` on the held-out split."""

    def evaluate(candidate: str, context: RunContext) -> dict[str, float]:
        if candidate == "baseline":
            return {"score": 0.0}
        level = effect if context.rung.role == "confirm" else 0.1
        return {"score": level + _GROWTH_OFFSETS[context.seed % len(_GROWTH_OFFSETS)]}

    return evaluate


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
    assert "growth slope's lower bound" in result.reason
    assert len(ledger.run_records()) == 26
    assert len(ledger.run_records()) <= worst_evaluations
    assert ledger.spent_budget() == pytest.approx(7.5)
    assert ledger.spent_budget() <= worst_cost
    assert "extend" in _actions(ledger)
    scale_seeds = [
        record["payload"].get("seeds_run")
        for record in ledger.events("gate")
        if record["payload"].get("rung") == "scale"
    ]
    assert scale_seeds == [4, 5]
    text = str(check_study(study, pilot=False))
    assert "worst case   48 evaluations, cost 11" in text
    assert "4->12 seeds" in text


def test_constant_runner_path_is_unchanged(tmp_path: Path) -> None:
    result = run_study(_constant_study(), tmp_path)
    ledger = Ledger.open(tmp_path / "ledger.jsonl")

    assert result.verdict is Verdict.CONFIRMED
    assert result.reason == "confirm lower bound excludes zero"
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
    assert "growth slope's lower bound" in result.reason
    assert len(ledger.run_records()) == 26
    assert ledger.spent_budget() == pytest.approx(7.5)


def test_a_flat_effect_is_real_but_does_not_grow(tmp_path: Path) -> None:
    result = run_study(_grows_study(_flat, name="flat"), tmp_path)

    assert result.verdict is Verdict.INCONCLUSIVE
    assert "the effect is real, but it was not shown to grow with compute" in result.reason
    assert "slope" in result.reason and "confidence interval" in result.reason
    assert result.reason in result.summary


@pytest.mark.parametrize("held_out_effect", [0.3, 0.02])
def test_a_held_out_difference_is_not_read_as_growth_or_shrinkage(held_out_effect: float, tmp_path: Path) -> None:
    """The slope uses development rungs only; a held-out effect three times larger used to end CONFIRMED."""
    result = run_study(_grows_study(_flat_with_held_out(held_out_effect), name="shifted"), tmp_path)

    assert result.verdict is Verdict.INCONCLUSIVE
    assert "not shown to grow with compute" in result.reason


def test_trend_simulation_reports_the_expected_directions() -> None:
    rows = run_grid(reps=100, seed=3, sd_ratios=(0.25, 0.5))
    by_key = {(row.truth, row.sd_ratio): row for row in rows}

    assert len(rows) == 8
    assert by_key[("grows", 0.25)].confirmed.estimate > 0.8
    assert by_key[("shrinks", 0.25)].killed.estimate > 0.5
    assert by_key[("flat", 0.25)].killed.estimate < 0.1
    assert by_key[("flat", 0.25)].confirmed.estimate <= 0.05
    assert by_key[("null", 0.25)].confirmed.estimate <= 0.05
    assert by_key[("null", 0.25)].unpromising.estimate > 0.5
    assert by_key[("grows", 0.25)].confirm_only.estimate > 0.8


def test_a_held_out_shift_does_not_raise_false_confirmed_for_a_flat_effect() -> None:
    """A +0.03 held-out shift gave 39% false CONFIRMED when the confirm rung was a slope point."""
    config = TrendConfig(held_out_shift=0.03)
    row = run_row("flat", config, ratio=0.35, reps=300, rng_seed=5)

    assert row.reached.estimate > 0.9
    assert row.confirmed.estimate <= 0.06
