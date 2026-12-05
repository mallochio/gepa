"""Tests for whole-ladder power in study.check()."""

from __future__ import annotations

import random
from pathlib import Path

from gepa.oa.study import Arm, Claim, Ladder, Rung, RunContext, Split, Splits, Study, check_study, run_study
from gepa.oa.study.gates import Verdict
from gepa.oa.study.item_simulation import ItemConfig, run_once
from gepa.oa.study.ladder_power import PowerPlan, ladder_power
from gepa.oa.study.trend_simulation import TrendConfig, run_row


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


def _runner_power(seeds: int, sd: float, trials: int, tmp_path: Path) -> float:
    """Return the CONFIRMED rate of the real runner at a true effect of smallest_effect."""
    confirmed = 0
    for trial in range(trials):

        def evaluator(candidate: str, context: RunContext, trial: int = trial) -> dict[str, float]:
            if candidate == "baseline":
                return {"score": 0.0}
            return {"score": 0.1 + random.Random(f"{trial}|{context.rung.label}|{context.seed}").gauss(0.0, sd)}

        study = Study(
            name="power",
            hypothesis="The treatment improves the score.",
            baseline=Arm("baseline", "baseline"),
            treatment=Arm("treatment", "treatment"),
            evaluator=evaluator,
            splits=Splits(Split("dev", tuple(range(200))), Split("held-out", tuple(range(200, 400)))),
            claim=Claim(metric="score", smallest_effect=0.1, expected_seed_sd=sd),
            ladder=Ladder(rungs=_rungs(seeds)),
        )
        confirmed += run_study(study, tmp_path / f"{seeds}-{sd}-{trial}").verdict is Verdict.CONFIRMED
    return confirmed / trials


def test_check_power_matches_the_runner(tmp_path: Path) -> None:
    """Include the runner's pre-rung power stop, which halves six-seed power at SD 0.8x."""
    reported = ladder_power(_plan(6, 0.8), trials=600, rng_seed=7).power
    observed = _runner_power(6, 0.08, 200, tmp_path)
    assert abs(reported - observed) <= 0.10, (reported, observed)


def test_growing_check_power_matches_the_runner_with_the_slope_on_development_rungs() -> None:
    """The slope uses the two development rungs; counting the held-out confirm rung would report far more power."""
    config = TrendConfig(seeds=10, dev_scales=(1.0, 2.0), confirm_scale=4.0)
    plan = PowerPlan(config.rungs(), "grows", 0.5, 0.1, 0.05, 0.8, 0.02, 1.05)
    reported = ladder_power(plan, trials=600, rng_seed=7).power
    observed = run_row("grows", config, ratio=0.2, reps=300, rng_seed=3).confirmed.estimate

    assert abs(reported - observed) <= 0.10, (reported, observed)


def test_default_six_seeds_is_a_screen_at_point_eight() -> None:
    text = str(check_study(_study(6, 0.08), pilot=False))

    assert "whole ladder at 6 seeds: about 25% power" in text
    assert "needs 11 seeds for 80%" in text
    assert "this ladder is a screen" in text
    assert "ok:" not in text


def test_eleven_seeds_are_confirmatory_at_point_eight() -> None:
    text = str(check_study(_study(11, 0.08), pilot=False))

    assert "whole ladder at 11 seeds" in text
    assert "needs 11 seeds for 80%" in text
    assert "ok:" in text
    assert "this ladder is a screen" not in text


def test_check_power_is_deterministic() -> None:
    study = _study(6, 0.08)

    assert str(check_study(study, pilot=False)) == str(check_study(study, pilot=False))


def _item_study(items: int, seeds: int, claim: Claim) -> Study:
    """Return a three-rung study whose splits each hold ``items`` evaluation items."""
    rungs = tuple(
        Rung(label, scale, items, seeds, scale, label) for label, scale in (("screen", 1.0), ("scale", 2.0), ("confirm", 4.0))
    )
    return Study(
        name="items",
        hypothesis="The treatment improves the score.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=lambda candidate, context: {"score": 0.0},
        splits=Splits(Split("dev", tuple(range(items))), Split("held-out", tuple(range(items, 2 * items)))),
        claim=claim,
        ladder=Ladder(rungs=rungs),
    )


def test_check_says_when_no_seed_count_can_make_up_for_too_few_items() -> None:
    claim = Claim(smallest_effect=0.1, expected_seed_sd=0.06, covers="seeds_and_items")
    text = str(check_study(_item_study(24, 6, claim), pilot=False))

    assert "the confirm test counts seeds and the choice of its 24 held-out items; expected_item_sd 0.5" in text
    assert "no seed count up to 64 reaches the target" in text
    assert "the evaluation sets are too small: with 24 development and 24 held-out items, more seeds cannot reach" in text
    assert "this claim needs about 394 held-out items and as many development items" in text
    assert "confirm test seed-and-item interval, 6 seeds x 24 items" in text


def test_check_power_for_a_claim_that_covers_items_depends_on_the_number_of_items() -> None:
    claim = Claim(smallest_effect=0.1, expected_seed_sd=0.06, covers="seeds_and_items")
    enough = str(check_study(_item_study(420, 14, claim), pilot=False))
    seeds_only = str(check_study(_item_study(24, 6, Claim(smallest_effect=0.1, expected_seed_sd=0.06)), pilot=False))

    assert "ok: the declared seeds reach the target on this ladder" in enough
    assert "too small" not in enough
    assert "items" not in seeds_only.split("  power")[1].split("  skew check")[0]


def test_check_power_with_items_matches_the_runner() -> None:
    """Eight seeds on 80 freshly sampled items per study, a true effect of smallest_effect on both splits."""
    config = ItemConfig(seeds=8, items=80, item_sd=0.2, seed_sd=0.04, residual_sd=0.05)
    truth = config.truth("continuous", config.smallest_effect, config.smallest_effect)
    study = config.study(truth, "seeds_and_items", rng_seed=11)
    runs = [run_once(study, truth) for _ in range(200)]
    runner = sum(run.verdict is Verdict.CONFIRMED for run in runs) / len(runs)
    plan = PowerPlan(study.ladder.rungs, "constant", 0.5, 0.1, 0.05, 0.8, 0.04, 1.05, "warn", item_sd=0.2)

    assert abs(ladder_power(plan, trials=600).power - runner) < 0.09
