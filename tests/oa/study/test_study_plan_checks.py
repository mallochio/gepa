"""Tests for registration checks and the study dry run."""

from __future__ import annotations

from dataclasses import replace

import pytest

from gepa.oa.study import (
    Arm,
    Claim,
    Ladder,
    Rung,
    Split,
    Splits,
    Study,
    SyntheticArmEvaluator,
    check_study,
    confirm,
    ladder,
    run_study,
    scale,
    screen,
)
from gepa.oa.study.gates import EffectType
from gepa.oa.study.simulation import effect_for_sd_ratio
from gepa.oa.study.stats import MAX_SAMPLE_SIZE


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


def test_a_plan_needing_more_seeds_than_the_search_limit_is_rejected_even_with_more_declared() -> None:
    seeds = MAX_SAMPLE_SIZE + 1
    rungs = (Rung("screen", 1.0, seeds, seeds, 1.0, "screen"), Rung("confirm", 2.0, seeds, seeds, 2.0, "confirm"))

    with pytest.raises(ValueError, match="No seed count is enough"):
        _study(claim=Claim(smallest_effect=0.1, expected_seed_sd=10_000.0), ladder=Ladder(rungs=rungs))


@pytest.mark.parametrize("covers", ["seeds", "seeds_and_items"])
@pytest.mark.parametrize("seed_sd", [10_000.0, 1e300])
def test_check_reports_a_plan_past_the_sample_size_limit_without_raising(covers: str, seed_sd: float) -> None:
    """A plan that reaches check() without construction's power check, as an edited spec could, still gets a report."""
    study = _study()
    object.__setattr__(study, "claim", replace(study.claim, expected_seed_sd=seed_sd, covers=covers))

    report = str(study.check(pilot=False))

    assert "whole ladder at 2 seeds: about 0% power" in report
    assert "reachable" in report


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


@pytest.mark.parametrize(
    ("written_out", "named"),
    [
        (
            Ladder(
                rungs=(
                    Rung("screen", 100, 8, 2, 100 / 100, "screen"),
                    Rung("scale", 200, 8, 2, 200 / 100, "scale"),
                    Rung("confirm", 400, 8, 2, 400 / 100, "confirm"),
                )
            ),
            ladder(screen(100), scale(200), confirm(400), seeds=2, items=8),
        ),
        (
            Ladder(
                rungs=(
                    Rung("screen-300", 300.0, 4, 2, 1.0, "screen"),
                    Rung("scale-600", 600.0, 8, 2, 2.0, "scale"),
                    Rung("confirm-900", 900.0, 8, 2, 4.0, "confirm"),
                ),
                first_seed=1000,
                budget=60.0,
            ),
            ladder(
                screen(300.0, label="screen-300", items=4),
                scale(600.0, label="scale-600"),
                confirm(900.0, label="confirm-900", cost=4.0),
                seeds=2,
                items=8,
                first_seed=1000,
                budget=60.0,
            ),
        ),
        (
            Ladder(
                rungs=(
                    Rung("screen", 1, 8, 2, 2, "screen"),
                    Rung("confirm", 3, 8, 2, 5, "confirm"),
                )
            ),
            ladder(screen(1, cost=2), confirm(3, cost=5), seeds=2, items=8),
        ),
    ],
    ids=["template", "calibration", "whole-number-cost"],
)
def test_named_rungs_hash_like_the_written_out_ladder(written_out: Ladder, named: Ladder) -> None:
    assert _study(ladder=named).spec_hash() == _study(ladder=written_out).spec_hash()


def test_named_rungs_keep_compute_as_written() -> None:
    as_int = _study(ladder=ladder(screen(1), confirm(2), seeds=2, items=8))
    as_float = _study(ladder=ladder(screen(1.0), confirm(2.0), seeds=2, items=8))

    assert as_int.spec_hash() != as_float.spec_hash()


def test_named_rungs_keep_the_ladder_rules() -> None:
    with pytest.raises(ValueError, match="confirm rung must be last"):
        ladder(screen(1), confirm(2), scale(3), seeds=2, items=8)
    with pytest.raises(ValueError, match="screen compute must be positive"):
        screen(0)
    with pytest.raises(ValueError, match="rung label must not be empty"):
        screen(1, label="")
    with pytest.raises(TypeError, match="seed_cap is written out as Ladder"):
        ladder(screen(1), Rung("confirm", 2, 8, 2, 2, "confirm"), seeds=2, items=8)
    with pytest.raises(TypeError, match="seed_cap is written out as Ladder"):
        ladder(Rung("screen", 1, 8, 2, 1, "screen"), confirm(2), seeds=2, items=8)
    with pytest.raises(ValueError, match="divisible by seeds") as error:
        ladder(screen(1.0), scale(2.0), confirm(4.0), seeds=7, items=120)
    assert "seed_cap" not in str(error.value)
    assert "change seeds to 6, which divides 120" in str(error.value)
    assert "items to 126, a multiple of 7" in str(error.value)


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


def test_a_spec_without_the_stated_reason_keeps_its_registered_hash() -> None:
    assert _study().spec_hash() == "ed0b8f8f7fe2f0d1cd9d4a2ae956a222d807ac027eb0a85abb3a50bb37302283"


def test_the_stated_reason_and_arm_changes_are_printed_and_hashed(tmp_path) -> None:
    plain = _study()
    stated = replace(
        plain,
        why="Copied prompt tokens may slow learning the answer.",
        population="tiny character models learning addition",
        treatment=Arm("treatment", "treatment", change="loss on answer tokens only"),
    )

    check = str(check_study(stated, pilot=False))
    summary = run_study(stated, tmp_path).summary
    assert "  why          Copied prompt tokens may slow learning the answer." in check
    assert "  arms         baseline: no change stated" in check
    assert "               treatment: loss on answer tokens only" in check
    assert "Why this study: Copied prompt tokens may slow learning the answer." in summary
    assert "Population: tiny character models learning addition" in summary
    assert "Arms: baseline (no change stated); treatment (loss on answer tokens only)" in summary
    assert "why" not in str(check_study(plain, pilot=False)).split("\n")[1]
    assert len({plain.spec_hash(), stated.spec_hash(), replace(stated, why="Another reason.").spec_hash()}) == 3
