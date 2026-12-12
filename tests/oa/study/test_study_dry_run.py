"""The dry run's preflight lines: a failure names its rung, and the pilot still runs when only later rungs fail."""

from __future__ import annotations

from gepa.oa.study import Arm, CheckResult, Claim, Split, Splits, Study, check, confirm, ladder, screen


def _score(candidate, context):
    return {"score": candidate}


def _study(*checks) -> Study:
    return Study(
        name="dry",
        hypothesis="The treatment raises the score.",
        baseline=Arm("baseline", 0.0),
        treatment=Arm("treatment", 0.2),
        evaluator=_score,
        splits=Splits(dev=Split("dev", tuple(range(8))), held_out=Split("held-out", tuple(range(8, 16)))),
        claim=Claim(metric="score", smallest_effect=0.1, expected_seed_sd=0.02),
        ladder=ladder(screen(1), confirm(2), seeds=4, items=8),
        checks=checks,
    )


def test_a_check_that_fails_only_at_confirm_is_named_by_its_rung_and_the_pilot_still_runs() -> None:
    @check("my: confirm only")
    def confirm_only(settings, run):
        return CheckResult(run.rung.role != "confirm", f"fails at {run.rung.label}")

    report = _study(confirm_only).check()

    assert "    FAILED my: confirm only (baseline on confirm): fails at confirm" in str(report)
    assert "  preflight    a check fails on a later rung; a run ends INADMISSIBLE there unless an earlier rung" in str(
        report
    )
    assert set(report.metrics) == {"baseline", "treatment"}
