"""Multiplying every score and the smallest effect by one constant does not change the verdict or the gate path.

Each scenario reaches one verdict path: the seed-only and the seed-and-item confirm intervals, a first-screen
kill, a later rung that measured no gain, the power stop before a rung, and a rung that extends its seeds. The
constants run from below the smallest normal float to just under the 1e50 limit on scores.
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Callable
from dataclasses import replace
from functools import cache
from pathlib import Path

import pytest

from gepa.oa.study import (
    Arm,
    Claim,
    EvaluationResult,
    Ladder,
    Ledger,
    RunContext,
    Rung,
    Split,
    Splits,
    Study,
    Verdict,
    confirm,
    ladder,
    run_study,
    screen,
)

CONSTANTS = (1e-310, 1e-170, 1e-8, 3.0, 1e8, 1e49)
LIFTS = {"confirm": 0.2, "items-confirm": 0.2, "items-inconclusive": 0.15, "kill": 0.0, "power": 0.2, "fade": 0.2}
GROWTH_OFFSETS = (0.002, -0.002, 0.001, -0.001, 0.002, -0.002, 0.001, -0.001, 0.002, -0.002, 0.001, -0.001)
EXPECTED = {
    "confirm": "confirmed",
    "items-confirm": "confirmed",
    "items-inconclusive": "inconclusive",
    "kill": "killed",
    "power": "unaffordable",
    "fade": "unpromising",
    "extend": "confirmed",
}


def _items(kind: str, c: float, offset: float = 0.0) -> Callable[[str, RunContext], EvaluationResult]:
    """Return an evaluator that scores 16 items per run, everything multiplied by ``c`` and then shifted by ``offset``."""

    def evaluate(candidate: str, context: RunContext) -> EvaluationResult:
        noise = random.Random(f"{candidate}-{context.seed}-{context.rung.label}-{kind}")
        treated = context.arm.name == "treatment"
        faded = kind == "fade" and context.rung.label != "screen"
        lift = (-0.05 if faded else LIFTS[kind]) if treated else 0.0
        diverged = 0.6 if kind == "power" and treated and context.rung.label == "screen" and context.seed == 0 else 0.0
        spread = 0.5 if kind == "items-inconclusive" else 0.05
        varied = 0.4 if kind == "items-inconclusive" and treated else 0.0
        scores = {}
        for item in context.split.items[: context.rung.examples]:
            level = (item * 7919) % 5 - 2
            scores[f"q{item}"] = c * (
                0.3 + spread * level / 2 + varied * level + lift + diverged + noise.gauss(0, 0.02)
            )
        return EvaluationResult({"score": statistics.fmean(scores.values())}, {"item_scores": scores})

    return evaluate


def _growth(c: float) -> Callable[[str, RunContext], dict[str, float]]:
    """Return the extension tests' growing effect, multiplied by ``c``."""

    def evaluate(candidate: str, context: RunContext) -> dict[str, float]:
        if candidate == "baseline":
            return {"score": 0.0}
        effect = 0.1 * (context.rung.scale / 4.0) ** 0.5
        return {"score": c * (effect + GROWTH_OFFSETS[context.seed % len(GROWTH_OFFSETS)])}

    return evaluate


def _scenario(kind: str, c: float, offset: float = 0.0) -> Study:
    """Return one scenario's study with its scores and its smallest effect multiplied by ``c``."""
    if kind == "extend":
        rungs = (Rung("screen", 1.0, 48, 4, 1.0, "screen", 12), Rung("scale", 2.0, 48, 4, 2.0, "scale", 8))
        claim = Claim(smallest_effect=0.1 * c, expected_seed_sd=0.05 * c)
        ladder = Ladder(rungs=(*rungs, Rung("confirm", 4.0, 48, 4, 4.0, "confirm")), effect_over_compute="grows")
        evaluator: object = _growth(c)
    else:
        covers = "seeds_and_items" if kind.startswith("items") else "seeds"
        claim = Claim(smallest_effect=0.1 * c, expected_seed_sd=0.03 * c, covers=covers)
        screen, scale = Rung("screen", 1.0, 16, 4, 1.0, "screen"), Rung("scale", 2.0, 16, 4, 2.0, "scale", seed_cap=8)
        ladder = Ladder(rungs=(screen, scale, Rung("confirm", 4.0, 16, 4, 4.0, "confirm")))
        evaluator = _items(kind, c, offset)
    splits = Splits(Split("dev", tuple(range(48))), Split("held-out", tuple(range(48, 96))))
    arms = (Arm("baseline", "baseline"), Arm("treatment", "treatment"))
    return Study(kind, "The treatment improves the score.", *arms, evaluator, splits, claim, ladder)


def _path(kind: str, c: float, root: Path) -> tuple[str, list[tuple[str, str, object]]]:
    """Return a scenario's verdict and the rung, action, and seed count of every gate it wrote."""
    result = run_study(_scenario(kind, c), root / f"{kind}-{c!r}")
    gates = Ledger.open(result.ledger_path).events("gate")
    return result.verdict.value, [
        (g["payload"]["rung"], g["payload"]["action"], g["payload"].get("seeds_run")) for g in gates
    ]


@cache
def _reference(kind: str, root: Path) -> tuple[str, list[tuple[str, str, object]]]:
    return _path(kind, 1.0, root)


@pytest.mark.parametrize("offset", [0.1, -0.3, 1e6], ids=repr)
@pytest.mark.parametrize("kind", ["items-confirm", "items-inconclusive", "confirm", "kill"])
def test_adding_a_constant_to_every_score_does_not_change_the_verdict(
    tmp_path_factory: pytest.TempPathFactory, kind: str, offset: float
) -> None:
    root = tmp_path_factory.getbasetemp() / "scale-reference"
    shifted = run_study(_scenario(kind, 1.0, offset), tmp_path_factory.mktemp("shifted"))

    assert shifted.verdict.value == _reference(kind, root)[0]


@pytest.mark.parametrize("c", CONSTANTS, ids=repr)
@pytest.mark.parametrize("kind", EXPECTED)
def test_the_verdict_and_gate_path_do_not_depend_on_the_unit_of_the_scores(
    tmp_path_factory: pytest.TempPathFactory, kind: str, c: float
) -> None:
    root = tmp_path_factory.getbasetemp() / "scale-reference"
    reference = _reference(kind, root)

    assert reference[0] == EXPECTED[kind]
    assert kind != "extend" or any(action == "extend" for _, action, _ in reference[1])
    assert _path(kind, c, tmp_path_factory.mktemp("scaled")) == reference


def _traded_off(perturb: float, offset: float) -> Callable[[bool, RunContext], EvaluationResult]:
    """Return the reviewer's evaluator: held-out gains of 0.015625 +/- 0.25 that alternate by seed and item."""

    def score(candidate: bool, context: RunContext) -> EvaluationResult:
        start, held = 0.3125 + context.seed / 32, context.rung.role == "confirm"
        values = {}
        for item in context.split.items[: context.rung.examples]:
            gain = (0.015625 + (0.25 if (context.seed + item) % 2 else -0.25) if held else 0.125) if candidate else 0.0
            values[str(item)] = start + gain + offset + (perturb if candidate and held and (item, context.seed) == (24, 0) else 0.0)
        return EvaluationResult({"score": statistics.fmean(values.values())}, {"item_scores": values})

    return score


@pytest.mark.parametrize(("perturb", "offset"), [(0.0, 0.0), (0.0, 0.1), (0.001, 0.0)], ids=["control", "offset", "perturbed"])
def test_the_reviewers_traded_off_study_is_inconclusive_however_it_rounds(
    tmp_path: Path, perturb: float, offset: float
) -> None:
    study = Study(
        "bounded-item-scores",
        "Treatment improves a soft per-item score",
        Arm("baseline", False),
        Arm("treatment", True),
        _traded_off(perturb, offset),
        Splits(Split("dev", tuple(range(24))), Split("held-out", tuple(range(24, 48)))),
        Claim(smallest_effect=0.05, expected_seed_sd=0.003, covers="seeds_and_items"),
        ladder(screen(1), confirm(2), seeds=6, items=24),
    )

    assert run_study(study, tmp_path).verdict is Verdict.INCONCLUSIVE


def _power_line(study: Study) -> str:
    """Return the plan check's whole-ladder power line, which carries no number in the scores' unit."""
    return next(line for line in study.check(pilot=False).lines if "whole ladder at" in line)


@pytest.mark.parametrize("c", CONSTANTS, ids=repr)
def test_the_plan_check_reads_the_same_at_every_unit_and_names_an_item_sd_out_of_range(c: float) -> None:
    study = _scenario("items-confirm", c)
    in_units = replace(study, claim=replace(study.claim, expected_item_sd=0.3 * c))
    reference = _scenario("items-confirm", 1.0)

    assert _power_line(in_units) == _power_line(
        replace(reference, claim=replace(reference.claim, expected_item_sd=0.3))
    )
    report = str(study.check(pilot=False))
    assert ("out of range: expected_item_sd 0.5 (the default" in report) is (c < 1e-3)
