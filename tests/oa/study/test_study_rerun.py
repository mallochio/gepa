"""Refused operations in a registered run directory."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from _confirm_helpers import GuardDropEvaluator, InterruptingEvaluator, make_effect, make_study

from gepa.oa.study import Ledger, SpecChangedError, Study, StudyResult, Verdict, open_confirm_split, run_study


def _other_claim(study: Study) -> Study:
    return replace(study, claim=replace(study.claim, smallest_effect=0.3))


def _other_seed_count(study: Study) -> Study:
    rungs = tuple(replace(rung, seeds=rung.seeds - 1) for rung in study.ladder.rungs)
    return replace(study, ladder=replace(study.ladder, rungs=rungs))


def _other_reason(study: Study) -> Study:
    return replace(study, why="A reason written after the result.")


def _finished(study: Study, run_dir: Path) -> StudyResult:
    return run_study(study, run_dir)


def _interrupted(study: Study, run_dir: Path) -> None:
    evaluator = study.evaluator
    assert isinstance(evaluator, InterruptingEvaluator)
    evaluator.interrupt_after = 7
    with pytest.raises(KeyboardInterrupt):
        run_study(study, run_dir)
    evaluator.interrupt_after = None


def _gated_without_verdict(study: Study, run_dir: Path) -> StudyResult:
    result = run_study(study, run_dir)
    ledger_file = result.ledger_path
    lines = ledger_file.read_text(encoding="utf-8").splitlines(keepends=True)
    ledger_file.write_text("".join(lines[:-1]), encoding="utf-8")
    assert Ledger.open(ledger_file).entries[-1]["event"] == "gate"
    return result


@pytest.mark.parametrize("change", [_other_claim, _other_seed_count, _other_reason])
@pytest.mark.parametrize("state", [_finished, _interrupted, _gated_without_verdict])
def test_changed_spec_is_refused_and_writes_nothing(tmp_path: Path, state, change) -> None:
    clean = run_study(make_study(), tmp_path / "clean")
    evaluator = InterruptingEvaluator(make_effect())
    study = make_study(evaluator=evaluator)
    run_dir = tmp_path / "run"
    state(study, run_dir)
    ledger_file = run_dir / "ledger.jsonl"
    stored = ledger_file.read_bytes()
    calls = evaluator.calls

    with pytest.raises(SpecChangedError, match="registered to a different spec.*new run directory"):
        run_study(change(study), run_dir)

    assert ledger_file.read_bytes() == stored
    assert evaluator.calls == calls
    again = run_study(study, run_dir)
    assert clean.verdict is Verdict.CONFIRMED
    assert (again.verdict, again.reason, again.summary) == (clean.verdict, clean.reason, clean.summary)


def test_opening_the_confirm_split_with_a_changed_spec_is_refused(tmp_path: Path) -> None:
    study = make_study()
    first = run_study(study, tmp_path)
    ledger_file = tmp_path / "ledger.jsonl"
    stored = ledger_file.read_bytes()

    with pytest.raises(SpecChangedError, match="new run directory"):
        open_confirm_split(_other_claim(study), tmp_path)

    assert ledger_file.read_bytes() == stored
    assert run_study(study, tmp_path).verdict is first.verdict


@pytest.mark.parametrize(
    ("state", "message"), [(_finished, "already has a verdict"), (_gated_without_verdict, "terminal gate")]
)
@pytest.mark.parametrize(("verdict", "openings"), [(Verdict.CONFIRMED, 1), (Verdict.KILLED, 0)])
def test_opening_the_confirm_split_after_a_decision_is_refused(
    tmp_path: Path, state, message, verdict, openings
) -> None:
    evaluator = GuardDropEvaluator(make_effect()) if verdict is Verdict.KILLED else None
    study = make_study(evaluator=evaluator)
    first = state(study, tmp_path)
    assert first.verdict is verdict
    ledger_file = first.ledger_path
    assert Ledger.open(ledger_file).sealed_open_count() == openings
    stored = ledger_file.read_bytes()

    with pytest.raises(ValueError, match=message):
        open_confirm_split(study, tmp_path)

    assert ledger_file.read_bytes() == stored
    assert run_study(study, tmp_path) == first
    assert Ledger.open(ledger_file).has("verdict")


def test_opening_the_confirm_split_twice_after_promotion_is_inadmissible(tmp_path: Path) -> None:
    evaluator = InterruptingEvaluator(make_effect())
    study = make_study(evaluator=evaluator)
    assert open_confirm_split(study, tmp_path) is None
    evaluator.interrupt_after = 2 * study.ladder.rungs[0].seeds
    with pytest.raises(KeyboardInterrupt):
        run_study(study, tmp_path)
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    gate = ledger.last("gate")
    assert gate is not None and gate["payload"]["action"] == "promote"
    assert not ledger.has("verdict")

    result = open_confirm_split(study, tmp_path)

    assert result is not None and result.verdict is Verdict.INADMISSIBLE
    assert result.reason == "confirm split opened twice"
