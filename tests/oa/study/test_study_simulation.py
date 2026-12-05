"""The published rate tables are measured through the real runner."""

from __future__ import annotations

import random
import statistics
from pathlib import Path

import pytest

from gepa.oa.study import Claim, Ladder, run_study
from gepa.oa.study.gates import EffectType, Verdict
from gepa.oa.study.monte_carlo import (
    NOISES,
    SimulatedSeeds,
    run_once,
    seeded_rungs,
    simulated_study,
    standard_noise,
)
from gepa.oa.study.simulation import (
    DEFAULT_MIN_EFFECT,
    SimulationConfig,
    default_ladder,
    effect_for_sd_ratio,
    format_table,
    run_grid,
    run_row,
)
from gepa.oa.study.stats import wilson_interval
from gepa.oa.study.synthetic import Rung, SyntheticEvaluator


def test_default_ladder_is_six_six_six() -> None:
    ladder = default_ladder()

    assert [rung.role for rung in ladder] == ["screen", "scale", "confirm"]
    assert all(rung.seeds == 6 for rung in ladder)
    assert [rung.cost for rung in ladder] == [6.0, 48.0, 48.0]


def test_effect_for_sd_ratio_matches_the_declared_per_seed_sd() -> None:
    for ratio in (0.25, 0.80, 2.00):
        for effect_type in (EffectType.CONSTANT, EffectType.GROWS):
            evaluator = SyntheticEvaluator(effect_for_sd_ratio(ratio, effect_type))

            for rung in default_ladder():
                assert evaluator.design_sd(rung) == pytest.approx(ratio * DEFAULT_MIN_EFFECT)


@pytest.mark.parametrize("noise", NOISES)
def test_every_noise_shape_has_mean_zero_and_unit_sd(noise: str) -> None:
    rng = random.Random(11)
    draws = [standard_noise(noise, rng) for _ in range(200_000)]

    assert statistics.fmean(draws) == pytest.approx(0.0, abs=0.02)
    assert statistics.pstdev(draws) == pytest.approx(1.0, abs=0.12)


def test_skewed_and_rare_failure_noise_have_their_long_tail_toward_harm() -> None:
    for noise in ("skewed", "rare-failure"):
        rng = random.Random(3)
        draws = [standard_noise(noise, rng) for _ in range(50_000)]

        assert statistics.median(draws) > 0.0
        assert min(draws) < -2.5
        assert max(draws) < 1.0


def test_a_simulated_study_gets_the_verdict_the_file_backed_runner_gives(tmp_path: Path) -> None:
    def study(rng_seed: int):
        rungs = seeded_rungs(6)
        evaluator = SimulatedSeeds({rung.label: 0.1 for rung in rungs}, 0.08, rng_seed=rng_seed)
        return simulated_study(Claim(smallest_effect=0.1, expected_seed_sd=0.08), Ladder(rungs=rungs), evaluator)

    for rng_seed in range(8):
        on_disk = run_study(study(rng_seed), tmp_path / str(rng_seed))
        in_memory = run_once(study(rng_seed))

        assert (in_memory.verdict, in_memory.reason) == (on_disk.verdict, on_disk.reason)
    assert not Path("memory-ledger").exists()


def test_six_seed_power_at_the_noise_boundary_includes_the_stop_before_each_rung() -> None:
    """The runner confirms about 27% here; a simulation that skips the pre-rung power stop reports about 52%."""
    row = run_row(0.8, SimulationConfig(seeds=6), reps=400, seed=7)

    assert 0.19 <= row.power.estimate <= 0.35
    assert row.unaffordable.estimate > 0.4
    assert row.false_confirmed.estimate <= 0.02
    assert row.false_confirmed_dev_only.estimate <= 0.06


def test_a_null_study_ends_unpromising_and_never_unaffordable_for_a_non_positive_screen() -> None:
    rungs = seeded_rungs(6)
    evaluator = SimulatedSeeds({rung.label: 0.0 for rung in rungs}, 0.05, rng_seed=2)
    study = simulated_study(Claim(smallest_effect=0.1, expected_seed_sd=0.05), Ladder(rungs=rungs), evaluator)
    runs = [run_once(study) for _ in range(200)]

    unpromising = [run for run in runs if run.verdict is Verdict.UNPROMISING]
    assert unpromising and all("measured no gain" in run.reason for run in unpromising)
    assert not [run for run in runs if run.verdict is Verdict.UNAFFORDABLE and "non-positive" in run.reason]


def test_a_plan_the_constructor_rejects_is_listed_with_its_message() -> None:
    grid = run_grid(reps=5, sd_ratios=(0.25, 0.85), config=SimulationConfig(seeds=6))
    table = format_table(grid)

    assert [row.sd_ratio for row in grid.rows] == [0.25]
    assert [ratio for ratio, _ in grid.rejected] == [0.85]
    assert "Raise seeds to 7" in grid.rejected[0][1]
    assert "rejected when the Study is built" in table
    assert "dev-only effect: CONFIRMED" in table and "UNPROMISING" in table


def test_wilson_interval_matches_known_values() -> None:
    lower, upper = wilson_interval(0, 10)
    assert lower == pytest.approx(0.0, abs=1e-12)
    assert upper == pytest.approx(0.2775, abs=0.001)

    lower, upper = wilson_interval(5, 10)
    assert lower == pytest.approx(0.2366, abs=0.001)
    assert upper == pytest.approx(0.7634, abs=0.001)


def test_rung_role_is_validated() -> None:
    with pytest.raises(ValueError, match="role"):
        Rung(label="bad", scale=1.0, examples=10, seeds=2, cost=1.0, role="gate")
