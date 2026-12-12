"""Mistakes the plan checks flag, each against an honest control that stays quiet."""

from __future__ import annotations

import random
import statistics
import warnings
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from gepa.oa.study import (
    Arm,
    CheckResult,
    Claim,
    Ledger,
    RunContext,
    SpecChangedError,
    Split,
    Splits,
    Study,
    Verdict,
    check,
    open_confirm_split,
    run_study,
    split_disjointness_check,
)
from gepa.oa.study.ledger import LedgerIntegrityError
from gepa.oa.study.preflight.core import held_out_used_once

DEV = tuple(f"d{index}" for index in range(120))
HELD_OUT = tuple(f"h{index}" for index in range(120))
EFFECT = {"dev": 0.08, "held-out": 0.0}


def _study(evaluator, *, dev=DEV, held_out=HELD_OUT, name="mistakes", preflight=(), checks=None) -> Study:
    return Study(
        name=name,
        hypothesis="The treatment raises the score.",
        baseline=Arm("baseline", 0.0),
        treatment=Arm("treatment", 1.0),
        evaluator=evaluator,
        splits=Splits(dev=Split("dev", dev), held_out=Split("held-out", held_out)),
        claim=Claim(metric="score", smallest_effect=0.05, expected_seed_sd=0.02),
        preflight=preflight,
        checks=checks,
    )


def _honest(candidate: float, context: RunContext) -> dict[str, float]:
    """Read the items handed in; the treatment helps on dev only."""
    noise = random.Random(f"{context.seed}-{context.arm.name}-{context.rung.label}").gauss(0.0, 0.02)
    difficulty = statistics.fmean(int(item[1:]) % 7 for item in context.split.items) / 100
    return {"score": 0.6 - difficulty + candidate * EFFECT[context.split.name] + noise}


def _module_dev(candidate: float, context: RunContext) -> dict[str, float]:
    """Score the module-level dev list whatever split it is handed."""
    noise = random.Random(f"{context.seed}-{context.arm.name}-{context.rung.label}").gauss(0.0, 0.02)
    difficulty = statistics.fmean(int(item[1:]) % 7 for item in DEV) / 100
    return {"score": 0.6 - difficulty + candidate * EFFECT["dev"] + noise}


def _seedless(candidate: float, context: RunContext) -> dict[str, float]:
    """Read the items but never the seed."""
    return {"score": 0.6 + candidate * 0.08 + len(context.split.items) / 1e4}


def _lines(study: Study, marker: str) -> list[str]:
    return [line for line in str(study.check()).splitlines() if marker in line]


def test_pilot_flags_an_evaluator_that_ignores_its_split() -> None:
    assert _lines(_study(_module_dev), "pilot split  warning")
    assert not _lines(_study(_honest), "pilot split")


def test_pilot_and_summary_flag_an_evaluator_that_ignores_the_seed(tmp_path: Path) -> None:
    assert _lines(_study(_seedless), "pilot seeds  warning")
    assert not _lines(_study(_honest), "pilot seeds")
    seedless = run_study(_study(_seedless), tmp_path / "seedless")
    honest = run_study(_study(_honest, name="honest"), tmp_path / "honest")
    assert "Seed warning" in seedless.summary
    assert "Seed warning" not in honest.summary


def test_case_and_whitespace_copies_across_splits_warn() -> None:
    dev = tuple(f"the movie was good d{index}" for index in range(120))
    copies = tuple(f" The  movie was GOOD d{index} " for index in range(120))
    fresh = tuple(f"the movie was bad d{index}" for index in range(120))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        flagged = _study(_seedless, dev=dev, held_out=copies)
        _study(_seedless, dev=dev, held_out=fresh)
    assert len(caught) == 1
    assert "120 held-out items match development items" in str(caught[0].message)
    assert _lines(flagged, "warning: 120 held-out items match development items")


def test_held_out_used_once_refuses_a_second_spec_on_the_same_split(tmp_path: Path) -> None:
    checks = (split_disjointness_check(), held_out_used_once(tmp_path))
    first = _study(_honest, name="v1", preflight=checks)
    assert run_study(first, tmp_path / "v1").verdict is Verdict.INCONCLUSIVE
    assert run_study(first, tmp_path / "v1-again").verdict is Verdict.INCONCLUSIVE

    looser = replace(first, name="v2", claim=replace(first.claim, alpha=0.2))
    refused = run_study(looser, tmp_path / "v2")
    assert refused.verdict is Verdict.INADMISSIBLE
    assert "held-out split used once" in refused.reason

    reordered = replace(looser, splits=replace(first.splits, held_out=Split("renamed", HELD_OUT[::-1])))
    assert run_study(reordered, tmp_path / "v2-reordered").verdict is Verdict.INADMISSIBLE

    (tmp_path / "junk").mkdir()
    (tmp_path / "junk" / "ledger.jsonl").write_bytes(b"\xff")
    fresh = _study(_honest, name="v3", held_out=tuple(f"h{index}" for index in range(200, 320)), preflight=checks)
    assert run_study(fresh, tmp_path / "v3").verdict is not Verdict.INADMISSIBLE


def test_held_out_used_once_rechecks_a_resume_that_has_not_opened_the_split(tmp_path: Path) -> None:
    checks = (split_disjointness_check(), held_out_used_once(tmp_path))
    first = _study(_honest, name="v1", preflight=checks)
    append = Ledger.append

    def stop_before_opening(self: Ledger, event: str, payload: dict | None = None) -> dict:
        if event == "sealed_open":
            raise KeyboardInterrupt
        return append(self, event, payload)

    with patch.object(Ledger, "append", stop_before_opening), pytest.raises(KeyboardInterrupt):
        run_study(first, tmp_path / "v1")
    looser = replace(first, name="v2", claim=replace(first.claim, alpha=0.2))
    assert run_study(looser, tmp_path / "v2").verdict is not Verdict.INADMISSIBLE
    assert run_study(first, tmp_path / "v1").verdict is Verdict.INADMISSIBLE


def test_held_out_used_once_allows_fresh_items_that_reuse_the_same_ids(tmp_path: Path) -> None:
    def rows(text: str, start: int = 120) -> tuple[dict[str, str], ...]:
        return tuple({"id": f"r{index}", "text": f"{text} {index}"} for index in range(start, start + 120))

    def keyed(candidate: float, context: RunContext) -> dict[str, float]:
        noise = random.Random(f"{context.seed}-{context.arm.name}-{context.rung.label}").gauss(0.0, 0.02)
        return {"score": 0.6 + candidate * 0.08 + noise + len(context.split.items) / 1e4}

    def keyed_study(name: str, held_out: tuple[dict[str, str], ...], alpha: float) -> Study:
        return Study(
            name=name,
            hypothesis="The treatment raises the score.",
            baseline=Arm("baseline", 0.0),
            treatment=Arm("treatment", 1.0),
            evaluator=keyed,
            splits=Splits(dev=Split("dev", rows("dev", 0), "id"), held_out=Split("held-out", held_out, "id")),
            claim=Claim(metric="score", smallest_effect=0.05, expected_seed_sd=0.02, alpha=alpha),
            preflight=(held_out_used_once(tmp_path),),
        )

    run_study(keyed_study("v1", rows("first"), 0.05), tmp_path / "v1")
    assert run_study(keyed_study("v2", rows("second"), 0.2), tmp_path / "v2").verdict is not Verdict.INADMISSIBLE
    assert run_study(keyed_study("v3", rows("first")[::-1], 0.2), tmp_path / "v3").verdict is Verdict.INADMISSIBLE


def _counting(calls: list[int]):
    def evaluator(candidate: float, context: RunContext) -> dict[str, float]:
        calls.append(1)
        return _honest(candidate, context)

    return evaluator


def test_a_campaign_refuses_a_looser_alpha_in_another_directory(tmp_path: Path) -> None:
    first = _study(_honest, name="v1")
    assert run_study(first, campaign=tmp_path).verdict is Verdict.INCONCLUSIVE

    looser = replace(first, claim=replace(first.claim, alpha=0.2))
    refused = run_study(looser, campaign=tmp_path)
    assert refused.verdict is Verdict.INADMISSIBLE
    assert "already opened these held-out items" in refused.reason
    named = run_study(looser, tmp_path / "my-own-name")
    assert named.verdict is Verdict.INADMISSIBLE
    assert run_study(first, tmp_path / "copy-of-v1").verdict is Verdict.INADMISSIBLE
    assert open_confirm_split(looser, tmp_path / "by-hand").verdict is Verdict.INADMISSIBLE


def test_a_campaign_gives_one_held_out_look_to_studies_shopped_across_directories(tmp_path: Path) -> None:
    calls: list[int] = []
    tries = [
        replace(_study(_counting(calls), name=f"variant-{index}"), hypothesis=f"Variant {index}.") for index in range(3)
    ]
    assert run_study(tries[0], campaign=tmp_path).verdict is Verdict.INCONCLUSIVE
    one_study = len(calls)
    for study in (*tries[1:], tries[2]):
        refused = run_study(study, campaign=tmp_path)
        assert refused.verdict is Verdict.INADMISSIBLE
        assert "already opened these held-out items" in refused.reason
    assert len(calls) == one_study
    record = Ledger.open(tmp_path / "campaign.jsonl")
    assert [len(record.events(event)) for event in ("study", "opening", "refused")] == [3, 1, 2]


@pytest.mark.parametrize("damage", ["cut", "delete"])
def test_a_campaign_refuses_a_ledger_cut_back_before_its_held_out_opening(tmp_path: Path, damage: str) -> None:
    study = _study(_honest)
    ledger_file = run_study(study, campaign=tmp_path).ledger_path
    lines = ledger_file.read_text(encoding="utf-8").splitlines(keepends=True)
    opening = next(index for index, line in enumerate(lines) if '"sealed_open"' in line)
    ledger_file.write_text("".join(lines[:opening]) if damage == "cut" else "", encoding="utf-8")
    Ledger.open(ledger_file).verify()

    refused = run_study(study, campaign=tmp_path)
    assert refused.verdict is Verdict.INADMISSIBLE
    assert "no longer holds the held-out opening" in refused.reason
    assert Ledger.open(ledger_file).sealed_open_count() == 0


def test_a_campaign_resumes_and_reruns_the_same_spec_with_one_opening(tmp_path: Path) -> None:
    clean = run_study(_study(_honest), tmp_path / "clean")
    study = _study(_honest)
    append = Ledger.append

    def stop_after_opening(self: Ledger, event: str, payload: dict | None = None) -> dict:
        record = append(self, event, payload)
        if event == "sealed_open":
            raise KeyboardInterrupt
        return record

    with patch.object(Ledger, "append", stop_after_opening), pytest.raises(KeyboardInterrupt):
        run_study(study, campaign=tmp_path / "campaign")
    resumed = run_study(study, campaign=tmp_path / "campaign")
    stored = resumed.ledger_path.read_bytes()
    again = run_study(study, campaign=tmp_path / "campaign")
    assert (resumed.verdict, resumed.reason) == (again.verdict, again.reason) == (clean.verdict, clean.reason)
    assert resumed.ledger_path.read_bytes() == stored
    assert len(Ledger.open(tmp_path / "campaign" / "campaign.jsonl").events("opening")) == 1


def test_a_campaign_admits_fresh_held_out_items_that_reuse_the_same_ids(tmp_path: Path) -> None:
    def rows(text: str) -> tuple[dict[str, str], ...]:
        return tuple({"id": f"r{index}", "text": f"{text} {index}"} for index in range(120))

    def keyed(candidate: float, context: RunContext) -> dict[str, float]:
        noise = random.Random(f"{context.seed}-{context.arm.name}-{context.rung.label}").gauss(0.0, 0.02)
        return {"score": 0.6 + candidate * 0.08 + noise + len(context.split.items) / 1e4}

    def keyed_study(held_out: tuple[dict[str, str], ...]) -> Study:
        dev = Split("dev", tuple({"id": f"d{index}"} for index in range(120)), "id")
        return replace(_study(keyed), splits=Splits(dev=dev, held_out=Split("held-out", held_out, "id")))

    assert run_study(keyed_study(rows("first")), campaign=tmp_path).verdict is not Verdict.INADMISSIBLE
    assert run_study(keyed_study(rows("second")), campaign=tmp_path).verdict is not Verdict.INADMISSIBLE
    assert run_study(keyed_study(rows("first")[::-1]), campaign=tmp_path).verdict is Verdict.INADMISSIBLE


def test_a_campaign_refuses_a_spec_that_can_no_longer_be_hashed_and_writes_nothing(tmp_path: Path) -> None:
    state = [1]

    @check("my: state")
    def allowed():
        return CheckResult(state is not None, "")

    study = _study(_honest, checks=(allowed,))
    state[0] = object()

    with pytest.raises(SpecChangedError, match="can no longer be hashed"):
        run_study(study, campaign=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_campaign_matches_held_out_items_by_content_not_by_cluster_key(tmp_path: Path) -> None:
    def rows() -> tuple[dict[str, str], ...]:
        return tuple({"id": f"r{index}", "text": f"held {index}"} for index in range(120, 240))

    def keyed(candidate: float, context: RunContext) -> dict[str, float]:
        noise = random.Random(f"{context.seed}-{context.arm.name}-{context.rung.label}").gauss(0.0, 0.02)
        return {"score": 0.6 + candidate * 0.08 + noise + len(context.split.items) / 1e4}

    dev = Split("dev", tuple({"id": f"d{index}"} for index in range(120)), "id")
    first = replace(_study(keyed), name="v1", splits=Splits(dev=dev, held_out=Split("held-out", rows())))
    second = replace(
        first,
        name="v2",
        claim=replace(first.claim, alpha=0.2),
        splits=Splits(dev=dev, held_out=Split("held-out", rows(), "id")),
    )
    assert run_study(first, campaign=tmp_path).verdict is not Verdict.INADMISSIBLE
    assert Ledger.open(tmp_path / first.spec_hash()[:12] / "ledger.jsonl").sealed_open_count() == 1
    refused = run_study(second, campaign=tmp_path)
    assert refused.verdict is Verdict.INADMISSIBLE
    assert "already opened these held-out items" in refused.reason


def test_a_campaign_drops_a_torn_last_line_and_carries_on(tmp_path: Path) -> None:
    study = _study(_honest)
    run_study(study, campaign=tmp_path)
    record_file = tmp_path / "campaign.jsonl"
    good = record_file.read_bytes()
    record_file.write_bytes(good[:-15])
    looser = replace(study, name="v2", claim=replace(study.claim, alpha=0.2))
    refused = run_study(looser, campaign=tmp_path)
    assert refused.verdict is Verdict.INADMISSIBLE
    assert "already opened these held-out items" in refused.reason
    record = Ledger.open(record_file)
    assert len(record.events("torn_line_dropped")) == 1
    assert [len(record.events(event)) for event in ("study", "opening_started", "refused")] == [2, 1, 1]


def test_a_campaign_stops_on_a_damaged_record_before_writing_to_the_study(tmp_path: Path) -> None:
    study = _study(_honest)
    run_study(study, campaign=tmp_path)
    record_file = tmp_path / "campaign.jsonl"
    record_file.write_text(record_file.read_text().replace('"name":"mistakes"', '"name":"edited"', 1))
    looser = replace(study, name="v2", claim=replace(study.claim, alpha=0.2))
    with pytest.raises(LedgerIntegrityError, match=r"campaign\.jsonl.*restore"):
        run_study(looser, campaign=tmp_path)
    assert (tmp_path / looser.spec_hash()[:12] / "ledger.jsonl").read_text(encoding="utf-8") == ""


def test_a_campaign_refuses_a_second_study_when_the_first_was_cut_off_at_its_opening(tmp_path: Path) -> None:
    study = _study(_honest)
    append = Ledger.append

    def stop_after_opening(self: Ledger, event: str, payload: dict | None = None) -> dict:
        record = append(self, event, payload)
        if event == "sealed_open":
            raise KeyboardInterrupt
        return record

    with patch.object(Ledger, "append", stop_after_opening), pytest.raises(KeyboardInterrupt):
        run_study(study, campaign=tmp_path)
    calls: list[str] = []
    looser = replace(study, name="v2", claim=replace(study.claim, alpha=0.2), evaluator=_counting(calls))
    refused = run_study(looser, campaign=tmp_path)
    assert refused.verdict is Verdict.INADMISSIBLE
    assert "already opened these held-out items" in refused.reason
    assert calls == []
