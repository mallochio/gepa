"""The dry run's preflight lines: a failure names its rung, and the pilot still runs when only later rungs fail."""

from __future__ import annotations

from dataclasses import replace

from gepa.oa.study import (
    Arm,
    CheckResult,
    Claim,
    EvaluationResult,
    Search,
    Split,
    Splits,
    Study,
    check,
    confirm,
    ladder,
    screen,
)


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


def test_a_search_dry_run_does_not_claim_the_winner_passed_before_the_run_finds_it() -> None:
    @check("my: winner is valid")
    def winner_valid(settings):
        return CheckResult(settings != "invalid-winner", f"settings {settings}")

    lines = str(replace(_study(winner_valid), treatment=Search(seed=0.2, rung="screen")).check(pilot=False))

    assert (
        "checks passed for the baseline at every rung and the search seed at screen; "
        "the search winner is checked when the run finds it"
    ) in lines
    assert "for each arm" not in lines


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


def _seedless_items(candidate, context) -> EvaluationResult:
    return EvaluationResult(metrics={"score": candidate}, info={"item_scores": {"d0": candidate}})


def _seed_hints(study: Study) -> list[str]:
    return [line for line in str(study.check()).splitlines() if "pilot seeds  warning" in line]


def test_seed_hint_offers_seeds_and_items_only_when_the_claim_does_not_use_it() -> None:
    [plain] = _seed_hints(_study())
    assert 'Claim(covers="seeds_and_items")' in plain

    items = replace(_study(), evaluator=_seedless_items)
    items = replace(items, claim=replace(items.claim, covers="seeds_and_items"))
    [hint] = _seed_hints(items)
    assert "Pass context.seed to training and sampling" in hint
    assert 'covers="seeds_and_items"' not in hint
