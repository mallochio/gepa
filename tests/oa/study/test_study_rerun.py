"""A changed spec in a run directory that already holds a study."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from _confirm_helpers import InterruptingEvaluator, make_effect, make_study
from gepa.oa.study import Ledger, SpecChangedError, Study, Verdict, open_confirm_split, run_study


def _other_claim(study: Study) -> Study:
    return replace(study, claim=replace(study.claim, smallest_effect=0.3))


def _other_seed_count(study: Study) -> Study:
    rungs = tuple(replace(rung, seeds=rung.seeds - 1) for rung in study.ladder.rungs)
    return replace(study, ladder=replace(study.ladder, rungs=rungs))


@pytest.mark.parametrize("change", [_other_claim, _other_seed_count])
def test_changed_spec_in_a_finished_directory_is_refused_and_writes_nothing(tmp_path: Path, change) -> None:
    evaluator = InterruptingEvaluator(make_effect())
    study = make_study(evaluator=evaluator)
    first = run_study(study, tmp_path)
    ledger_file = tmp_path / "ledger.jsonl"
    stored = ledger_file.read_bytes()
    calls = evaluator.calls

    with pytest.raises(SpecChangedError, match="CONFIRMED.*new run directory"):
        run_study(change(study), tmp_path)

    assert ledger_file.read_bytes() == stored
    assert evaluator.calls == calls
    again = run_study(study, tmp_path)
    assert (again.verdict, again.reason, again.summary) == (first.verdict, first.reason, first.summary)
    assert first.verdict is Verdict.CONFIRMED
    assert ledger_file.read_bytes() == stored


def test_opening_the_confirm_split_with_a_changed_spec_in_a_finished_directory_is_refused(tmp_path: Path) -> None:
    study = make_study()
    first = run_study(study, tmp_path)
    ledger_file = tmp_path / "ledger.jsonl"
    stored = ledger_file.read_bytes()

    with pytest.raises(SpecChangedError, match="new run directory"):
        open_confirm_split(_other_claim(study), tmp_path)

    assert ledger_file.read_bytes() == stored
    assert run_study(study, tmp_path).verdict is first.verdict


def test_changed_spec_in_an_unfinished_directory_is_inadmissible(tmp_path: Path) -> None:
    evaluator = InterruptingEvaluator(make_effect(), interrupt_after=7)
    study = make_study(evaluator=evaluator)
    with pytest.raises(KeyboardInterrupt):
        run_study(study, tmp_path)
    evaluator.interrupt_after = None

    result = run_study(_other_claim(study), tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    assert "spec hash changed" in result.reason
    assert evaluator.calls == 7
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    verdict = ledger.last("verdict")
    assert verdict is not None
    assert verdict["payload"]["verdict"] == "inadmissible"
    assert run_study(study, tmp_path).verdict is Verdict.INADMISSIBLE
