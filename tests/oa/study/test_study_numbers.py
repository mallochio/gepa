"""Numbers the study reads from a run count the same whatever numeric type the evaluator returns them as."""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from gepa.oa.study import (
    Arm,
    Claim,
    EvaluationResult,
    Ledger,
    RunContext,
    Split,
    Splits,
    Study,
    Verdict,
    confirm,
    ladder,
    run_study,
    screen,
)

KINDS: dict[str, Callable[[float], object]] = {
    "int or float": lambda value: int(value) if value == int(value) else value,
    "numpy int64": lambda value: np.int64(value) if value == int(value) else np.float64(value),
    "numpy float32": np.float32,
    "zero-dimensional array": np.array,
    "Decimal": lambda value: Decimal(str(value)),
    "Fraction": lambda value: Fraction(str(value)),
}


def _study(kind: Callable[[float], object], budget: float | None) -> Study:
    """Return the reviewer's study, with every metric, item score, and cost of 1 passed as ``kind``."""

    def evaluate(candidate: float, context: RunContext) -> EvaluationResult:
        items = {str(item): kind(0.5 + candidate + (item % 3) / 8) for item in context.split.items}
        score = kind(0.5 + candidate + 0.125 + context.seed / 100)
        return EvaluationResult({"score": score}, {"cost": kind(1.0), "item_scores": items})

    return Study(
        "numbers",
        "Treatment improves the score",
        Arm("a", 0.0),
        Arm("b", 0.375),
        evaluate,
        Splits(Split("dev", tuple(range(24))), Split("test", tuple(range(24, 48)))),
        Claim(smallest_effect=0.25, expected_seed_sd=0.03, covers="seeds_and_items"),
        ladder(screen(1), confirm(2), seeds=6, items=24, budget=budget),
    )


@pytest.mark.parametrize("kind", KINDS.values(), ids=KINDS.keys())
def test_any_real_number_type_charges_the_budget_and_stores_the_same_ledger(
    tmp_path: Path, kind: Callable[[float], object]
) -> None:
    _check_budget(tmp_path, kind)


def test_a_zero_dimensional_torch_tensor_counts_as_a_number(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    _check_budget(tmp_path, torch.tensor)


def _check_budget(tmp_path: Path, kind: Callable[[float], object]) -> None:
    """Assert the budget stops the study before the held-out opening, and the study confirms without a budget."""
    plain = run_study(_study(KINDS["int or float"], 3.0), tmp_path / "plain")
    typed = run_study(_study(kind, 3.0), tmp_path / "typed")
    unbudgeted = run_study(_study(kind, None), tmp_path / "unbudgeted")

    assert typed.verdict is plain.verdict is Verdict.UNAFFORDABLE
    assert Ledger.open(typed.ledger_path).sealed_open_count() == 0
    assert unbudgeted.verdict is Verdict.CONFIRMED
    if kind in (KINDS["int or float"], KINDS["numpy int64"]):
        assert typed.ledger_path.read_bytes() == plain.ledger_path.read_bytes()
