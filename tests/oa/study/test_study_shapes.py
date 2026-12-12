"""The four task-shape examples run through the same public API, and the quickstart's --run writes its ledger."""

from __future__ import annotations

from pathlib import Path

import pytest

from examples.study import quickstart
from examples.study.shapes import TASK_SHAPES, build_study
from gepa.oa.study import Arm, Ledger, Split, Splits, Study, Verdict, run_study


@pytest.mark.parametrize("shape", TASK_SHAPES)
def test_shape_reaches_a_ledger_verdict(shape: str, tmp_path: Path) -> None:
    result = run_study(build_study(shape), tmp_path)

    assert result.verdict is Verdict.CONFIRMED
    assert result.summary.startswith("Gauntlet study:")


def test_smallest_study_uses_defaults_and_accepts_a_metrics_mapping(tmp_path: Path) -> None:
    def evaluate(candidate: str, context: object) -> dict[str, float]:
        del context
        return {"score": 1.0 if candidate == "treatment" else 0.5}

    study = Study(
        name="smallest",
        hypothesis="The treatment raises the score.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=evaluate,
        splits=Splits(Split("dev", (1, 2, 3)), Split("held-out", (4, 5, 6))),
    )
    result = run_study(study, tmp_path)

    assert study.claim.alpha == pytest.approx(0.05)
    assert study.claim.target_power == pytest.approx(0.8)
    assert len(study.ladder.rungs) == 3
    assert result.verdict is Verdict.CONFIRMED


def test_quickstart_run_writes_the_ledger_the_guide_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    quickstart.main([])
    assert not (tmp_path / "runs").exists()

    quickstart.main(["--run"])
    ledger = Ledger.open(tmp_path / "runs" / "tiny-lift" / "ledger.jsonl")
    assert len(ledger.run_records()) == 36
    assert ledger.sealed_open_count() == 1
    assert ledger.spent_budget() == pytest.approx(7.0)
    assert [record["payload"]["action"] for record in ledger.events("gate")] == ["promote", "promote", "confirm"]
