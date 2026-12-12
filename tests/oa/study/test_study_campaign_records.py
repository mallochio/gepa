"""A campaign's record: held-out items matched by content, torn and damaged lines, and a cut-off opening."""

from __future__ import annotations

import random
import statistics
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from gepa.oa.study import Arm, Claim, Ledger, RunContext, Split, Splits, Study, Verdict, run_study
from gepa.oa.study.ledger import LedgerIntegrityError

DEV = tuple(f"d{index}" for index in range(120))
HELD_OUT = tuple(f"h{index}" for index in range(120))
EFFECT = {"dev": 0.08, "held-out": 0.0}


def _study(evaluator) -> Study:
    return Study(
        name="mistakes",
        hypothesis="The treatment raises the score.",
        baseline=Arm("baseline", 0.0),
        treatment=Arm("treatment", 1.0),
        evaluator=evaluator,
        splits=Splits(dev=Split("dev", DEV), held_out=Split("held-out", HELD_OUT)),
        claim=Claim(metric="score", smallest_effect=0.05, expected_seed_sd=0.02),
    )


def _honest(candidate: float, context: RunContext) -> dict[str, float]:
    """Read the items handed in; the treatment helps on dev only."""
    noise = random.Random(f"{context.seed}-{context.arm.name}-{context.rung.label}").gauss(0.0, 0.02)
    difficulty = statistics.fmean(int(item[1:]) % 7 for item in context.split.items) / 100
    return {"score": 0.6 - difficulty + candidate * EFFECT[context.split.name] + noise}


def _counting(calls: list[int]):
    def evaluator(candidate: float, context: RunContext) -> dict[str, float]:
        calls.append(1)
        return _honest(candidate, context)

    return evaluator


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
    calls: list[int] = []
    looser = replace(study, name="v2", claim=replace(study.claim, alpha=0.2), evaluator=_counting(calls))
    refused = run_study(looser, campaign=tmp_path)
    assert refused.verdict is Verdict.INADMISSIBLE
    assert "already opened these held-out items" in refused.reason
    assert calls == []
