"""Tests for whole-ladder power in study.check()."""

from __future__ import annotations

import random

from gepa.oa.study import Arm, Claim, Ladder, Rung, Split, Splits, Study, check_study
from gepa.oa.study.gates import EffectType
from gepa.oa.study.ladder_power import PowerPlan, ladder_power
from gepa.oa.study.simulation import ScreenConfirmStudy, SimulationConfig, effect_for_sd_ratio

SEEDS = (4, 6, 8, 10, 12)
RATIOS = (0.25, 0.50, 0.75, 1.00)


def _rungs(seeds: int) -> tuple[Rung, ...]:
    examples = seeds * 10
    return (
        Rung("screen", 1.0, examples, seeds, 1.0, "screen"),
        Rung("scale", 2.0, examples, seeds, 2.0, "scale"),
        Rung("confirm", 4.0, examples, seeds, 4.0, "confirm"),
    )


def _plan(seeds: int, ratio: float) -> PowerPlan:
    return PowerPlan(_rungs(seeds), "constant", 0.5, 0.1, 0.05, 0.8, ratio * 0.1, 1.05)


def _study(seeds: int, sd: float) -> Study:
    def evaluator(candidate: str, context: object) -> dict[str, float]:
        del candidate, context
        return {"score": 0.0}

    return Study(
        name="power",
        hypothesis="The treatment improves the score.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=evaluator,
        splits=Splits(Split("dev", tuple(range(200))), Split("held-out", tuple(range(200, 400)))),
        claim=Claim(metric="score", smallest_effect=0.1, expected_seed_sd=sd),
        ladder=Ladder(rungs=_rungs(seeds)),
    )


def test_check_power_matches_the_screen_confirm_simulation() -> None:
    for ratio in RATIOS:
        effect = effect_for_sd_ratio(ratio, EffectType.CONSTANT, magnitude=0.1)
        for seeds in SEEDS:
            reported = ladder_power(_plan(seeds, ratio), trials=300, rng_seed=7).power
            study = ScreenConfirmStudy(effect=effect, rungs=_rungs(seeds), config=SimulationConfig(max_seeds=seeds))
            rng = random.Random(11)
            confirmed = sum(study.run(rng, bootstrap_resamples=2).verdict.value == "confirmed" for _ in range(300))
            assert abs(reported - confirmed / 300) <= 0.07, (ratio, seeds, reported, confirmed / 300)


def test_default_six_seeds_is_a_screen_at_point_eight() -> None:
    text = str(check_study(_study(6, 0.08), pilot=False))

    assert "whole ladder at 6 seeds: about 50% power" in text
    assert "needs 10 seeds for 80%" in text
    assert "this ladder is a screen" in text
    assert "ok:" not in text


def test_ten_seeds_are_confirmatory_at_point_eight() -> None:
    text = str(check_study(_study(10, 0.08), pilot=False))

    assert "whole ladder at 10 seeds" in text
    assert "needs 10 seeds for 80%" in text
    assert "ok:" in text
    assert "this ladder is a screen" not in text


def test_check_power_is_deterministic() -> None:
    study = _study(6, 0.08)

    assert str(check_study(study, pilot=False)) == str(check_study(study, pilot=False))
