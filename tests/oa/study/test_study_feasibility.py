"""Tests for the Phase 1 screen-then-confirm feasibility grid."""

from __future__ import annotations

from gepa.oa.study.feasibility import (
    DEFAULT_CONFIRM_SEEDS,
    DEFAULT_SCREEN_SEEDS,
    SD_RATIOS,
    SEED_COUNTS,
    format_cells,
    format_grid,
    run_grid,
    run_reference_grid,
    summarize,
)


def test_grid_is_complete_and_reproducible() -> None:
    first = run_grid(reps=20, n_resamples=10, seed=7)
    second = run_grid(reps=20, n_resamples=10, seed=7)

    assert len(first) == len(SD_RATIOS) * len(SEED_COUNTS)
    assert first == second
    assert {cell.status for cell in first} <= {"feasible", "borderline", "fails"}
    assert all(cell.screen_seeds == cell.confirm_seeds for cell in first)
    assert all(cell.reps == 20 for cell in first)


def test_two_seed_screen_is_unaffordable_under_the_power_check() -> None:
    cells = run_grid(reps=500, n_resamples=50, seed=0, sd_ratios=(0.50,), seed_counts=(2,))

    assert len(cells) == 1
    cell = cells[0]
    assert cell.unaffordable > 0.90
    assert cell.status == "fails"
    assert "power" in cell.failing_checks


def test_six_seed_low_noise_cell_passes_the_targets() -> None:
    cells = run_grid(reps=500, n_resamples=50, seed=0, sd_ratios=(0.25,), seed_counts=(6,))

    assert len(cells) == 1
    cell = cells[0]
    assert cell.false_confirmed <= 0.05
    assert cell.false_high <= 0.05
    assert cell.power >= 0.80
    assert cell.screen_kill <= 0.10
    assert cell.status != "fails"


def test_six_seed_high_noise_cell_is_unaffordable() -> None:
    cells = run_grid(reps=500, n_resamples=50, seed=0, sd_ratios=(1.00,), seed_counts=(6,))

    assert len(cells) == 1
    cell = cells[0]
    assert cell.power == 0.0
    assert cell.unaffordable > 0.80
    assert "power" in cell.failing_checks


def test_default_ladder_is_six_six_six() -> None:
    assert DEFAULT_SCREEN_SEEDS == 6
    assert DEFAULT_CONFIRM_SEEDS == 6

    cells = run_reference_grid(
        screen_seeds=DEFAULT_SCREEN_SEEDS,
        confirm_seeds=DEFAULT_CONFIRM_SEEDS,
        reps=20,
        n_resamples=10,
        sd_ratios=(0.50,),
    )

    assert len(cells) == 1
    assert cells[0].screen_seeds == 6
    assert cells[0].confirm_seeds == 6


def test_grid_formatting_and_summary_name_the_constraints() -> None:
    cells = run_grid(reps=20, n_resamples=10, seed=3)
    grid = format_grid(cells)
    table = format_cells(cells)
    summary = summarize(cells)

    assert "SD/smallest_effect" in grid
    assert "screen" in grid
    assert "screen" in table
    assert "90 cells" in summary
    assert "feasible" in summary
