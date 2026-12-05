"""Tests for registration checks and the study dry run."""

from __future__ import annotations

import pytest

from gepa.oa.study import Arm, Claim, Ladder, Rung, Split, Splits, Study, SyntheticArmEvaluator, check_study
from gepa.oa.study.gates import EffectType
from gepa.oa.study.simulation import effect_for_sd_ratio


def _arm(name: str) -> Arm:
    return Arm(name, name)


def _splits() -> Splits:
    return Splits(Split("search", tuple(range(8))), Split("confirm", tuple(range(8, 16))))


def _study(*, claim: Claim | None = None, ladder: Ladder | None = None) -> Study:
    return Study(
        name="plan-check",
        hypothesis="The treatment improves the score.",
        baseline=_arm("baseline"),
        treatment=_arm("treatment"),
        evaluator=SyntheticArmEvaluator(effect_for_sd_ratio(0.25, EffectType.CONSTANT, magnitude=0.2)),
        splits=_splits(),
        claim=claim or Claim(metric="score", smallest_effect=0.1, expected_seed_sd=0.02),
        ladder=ladder
        or Ladder(
            rungs=(
                Rung("screen", 1.0, 8, 2, 1.0, "screen"),
                Rung("confirm", 2.0, 8, 2, 2.0, "confirm"),
            ),
            budget=3.0,
        ),
    )


def test_underpowered_plan_names_the_three_fixes() -> None:
    with pytest.raises(ValueError, match="Raise seeds") as error:
        _study(claim=Claim(metric="score", smallest_effect=0.01, expected_seed_sd=0.5))

    assert "lower expected_seed_sd" in str(error.value)


def test_budget_that_cannot_reach_confirm_is_rejected() -> None:
    ladder = Ladder(
        rungs=(
            Rung("screen", 1.0, 8, 2, 1.0, "screen"),
            Rung("confirm", 2.0, 8, 2, 2.0, "confirm"),
        ),
        budget=1.0,
    )
    with pytest.raises(ValueError, match="cannot reach the confirm rung"):
        _study(ladder=ladder)


def test_overlapping_splits_are_rejected() -> None:
    with pytest.raises(ValueError, match="overlap"):
        Study(
            name="overlap",
            hypothesis="The treatment improves the score.",
            baseline=_arm("baseline"),
            treatment=_arm("treatment"),
            evaluator=SyntheticArmEvaluator(effect_for_sd_ratio(0.25, EffectType.CONSTANT, magnitude=0.2)),
            splits=Splits(Split("search", (1, 2, 3)), Split("confirm", (3, 4, 5))),
            claim=Claim(metric="score", smallest_effect=0.1, expected_seed_sd=0.02),
            ladder=Ladder(
                rungs=(Rung("screen", 1.0, 6, 2, 1.0, "screen"), Rung("confirm", 2.0, 6, 2, 2.0, "confirm")),
                budget=3.0,
            ),
        )


def test_decreasing_scales_are_rejected() -> None:
    with pytest.raises(ValueError, match="must not decrease"):
        Ladder(rungs=(Rung("screen", 2.0, 8, 2, 1.0, "screen"), Rung("confirm", 1.0, 8, 2, 2.0, "confirm")))


def test_unsupported_confirm_test_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported claim test"):
        Claim(metric="score", test="percentile_bootstrap")


def test_check_reports_cost_power_and_a_pilot() -> None:
    report = check_study(_study(), pilot=True)

    text = str(report)
    assert "worst case" in text
    assert "best case" in text
    assert "needs" in text
    assert "one-sided null rate 0.025" in text
    assert report.observed_sd is not None
    assert "baseline" in text and "treatment" in text
