"""The task-shape examples and the quickstart run through the public API, and a Study renders its spec sheet."""

from __future__ import annotations

from pathlib import Path

import pytest

from examples.study import quickstart
from examples.study.shapes import TASK_SHAPES, build_study
from gepa.oa.study import (
    Arm,
    CheckResult,
    Claim,
    Guard,
    Ledger,
    Split,
    Splits,
    Study,
    Verdict,
    check,
    confirm,
    ladder,
    run_study,
    scale,
    screen,
)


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


@check("my: mask matches arm")
def _mask_matches_arm() -> CheckResult:
    return CheckResult(True, "ok")


def _refuse(candidate: object, context: object) -> dict[str, float]:
    raise AssertionError("the sheet must not run the evaluator")


def _calibration_study() -> Study:
    return Study(
        name="calibration-brier",
        hypothesis="A Brier term lowers calibration error.",
        why="Cross-entropy alone rewards overconfidence.",
        population="four 20 Newsgroups classes",
        baseline=Arm("ce", {"brier": 0.0}, change="cross-entropy only"),
        treatment=Arm("ce+brier", {"brier": 0.75}),
        evaluator=_refuse,
        splits=Splits(Split("dev-docs", tuple(range(20))), Split("sealed-docs", tuple(range(20, 40)))),
        claim=Claim(
            metric="ece", direction="lower", smallest_effect=0.5, expected_seed_sd=0.1, guards=(Guard("f1", 0.01),)
        ),
        ladder=ladder(screen(300, label="screen-300"), scale(600), confirm(900), seeds=10, items=20),
        checks=(_mask_matches_arm,),
    )


def test_sheet_states_the_registered_plan_without_running_it() -> None:
    study = _calibration_study()
    before = study.spec_hash()
    sheet = study.sheet()

    assert study.spec_hash() == before
    assert sheet.startswith("# calibration-brier\n")
    assert "**Why.** Cross-entropy alone rewards overconfidence." in sheet
    assert "`ce`: cross-entropy only" in sheet
    assert "`ce+brier`: `{'brier': 0.75}`" in sheet
    assert "Metric `ece`; the claim is that the treatment makes it lower" in sheet
    assert "Guard `f1` (higher is better) may not get worse by more than 0.01." in sheet
    assert "| screen-300 (screen) | 300 | dev-docs | 10 | 20 |" in sheet
    assert "| scale | 600 | dev-docs | 10 | 20 |" in sheet
    assert "| confirm | 900 | sealed-docs | 10 | 20 |" in sheet
    assert "- core: splits disjoint" in sheet
    assert "- my: mask matches arm" in sheet
    assert sheet.rstrip().endswith(f"Spec hash `{before}`.")


def test_quickstart_prints_its_sheet(capsys: pytest.CaptureFixture[str]) -> None:
    quickstart.main(["--sheet"])
    out = capsys.readouterr().out

    assert out.startswith("# tiny-lift\n")
    assert "`treatment`: adds 0.08 to every score" in out
    assert f"Spec hash `{quickstart.build_study().spec_hash()}`." in out
