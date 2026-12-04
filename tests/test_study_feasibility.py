"""Tests for the Phase 1 feasibility grid."""

from __future__ import annotations

from gepa.oa.study.feasibility import (
    SD_RATIOS,
    SEED_COUNTS,
    format_grid,
    run_grid,
    summarize,
)


def test_grid_is_complete_and_reproducible() -> None:
    first = run_grid(reps=20, n_resamples=10, seed=7)
    second = run_grid(reps=20, n_resamples=10, seed=7)

    assert len(first) == len(SD_RATIOS) * len(SEED_COUNTS)
    assert first == second
    assert {cell.status for cell in first} <= {"feasible", "borderline", "fails"}
    assert all(cell.reps == 20 for cell in first)


def test_known_alpha_failure_cell_fails_at_high_noise() -> None:
    cells = run_grid(reps=300, n_resamples=50, seed=0, sd_ratios=(0.50,), seed_counts=(6,))

    assert len(cells) == 1
    cell = cells[0]
    # The percentile bootstrap at 2-6 seeds is anti-conservative around this
    # noise level; the simulation should show a clear false-CONFIRMED excess.
    assert cell.false_confirmed > 0.05
    assert cell.status == "fails"
    assert "alpha" in cell.failing_checks


def test_known_low_noise_cell_passes_the_targets() -> None:
    cells = run_grid(reps=500, n_resamples=50, seed=0, sd_ratios=(0.25,), seed_counts=(6,))

    assert len(cells) == 1
    cell = cells[0]
    assert cell.false_confirmed <= 0.05
    assert cell.false_high <= 0.05
    assert cell.power >= 0.80
    assert cell.screen_kill <= 0.10
    assert cell.status == "feasible"


def test_grid_formatting_and_summary_name_the_failure_region() -> None:
    cells = run_grid(reps=20, n_resamples=10, seed=3)
    grid = format_grid(cells)
    summary = summarize(cells)

    assert "SD/min_effect" in grid
    assert "0.50" in grid
    assert "90 cells" in summary
    assert "feasible" in summary
