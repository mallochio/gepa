"""A campaign's record: held-out items matched by content, torn and damaged lines, and a cut-off opening."""

from __future__ import annotations

import json
import random
import statistics
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from gepa.oa.study import (
    Arm,
    Claim,
    Ledger,
    RunContext,
    Split,
    Splits,
    Study,
    Verdict,
    open_confirm_split,
    register_study,
    run_study,
)
from gepa.oa.study.campaign import Campaign
from gepa.oa.study.ledger import LedgerIntegrityError
from gepa.oa.study.runner import run_on_ledger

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


def _is_held_out_run(record: dict) -> bool:
    return record["event"] == "run" and record["payload"].get("split") == "held-out"


def _interruptible(state: dict[str, int | None]):
    def evaluator(candidate: float, context: RunContext) -> dict[str, float]:
        if context.split.name == "held-out":
            state["held_out"] += 1
            if state["held_out"] == state["interrupt_at"]:
                raise KeyboardInterrupt
        return _honest(candidate, context)

    return evaluator


@pytest.mark.parametrize("damage", ["records", "verdict"])
def test_a_campaign_refuses_a_cut_after_the_opening_before_any_evaluation(tmp_path: Path, damage: str) -> None:
    calls: list[int] = []
    study = _study(_counting(calls))
    ledger_file = run_study(study, campaign=tmp_path).ledger_path
    lines = ledger_file.read_text(encoding="utf-8").splitlines(keepends=True)
    records = [json.loads(line) for line in lines]
    assert records[-1]["event"] == "verdict"
    if damage == "records":
        kept = lines[: next(index for index, record in enumerate(records) if _is_held_out_run(record))]
    else:
        kept = lines[:-1]
    ledger_file.write_text("".join(kept), encoding="utf-8")
    assert Ledger.open(ledger_file).sealed_open_count() == 1
    calls.clear()

    refused = run_study(study, campaign=tmp_path)
    assert refused.verdict is Verdict.INADMISSIBLE
    assert "no longer holds" in refused.reason
    assert calls == []


def test_a_campaign_resumes_an_interrupt_partway_through_the_held_out_runs(tmp_path: Path) -> None:
    clean = run_study(_study(_interruptible({"held_out": 0, "interrupt_at": None})), tmp_path / "clean")
    state: dict[str, int | None] = {"held_out": 0, "interrupt_at": 3}
    study = _study(_interruptible(state))
    with pytest.raises(KeyboardInterrupt):
        run_study(study, campaign=tmp_path / "campaign")
    state["interrupt_at"] = None
    resumed = run_study(study, campaign=tmp_path / "campaign")
    assert (resumed.verdict, resumed.reason) == (clean.verdict, clean.reason)
    assert resumed.ledger_path.read_bytes() == clean.ledger_path.read_bytes()


def test_a_campaign_resumes_a_crash_between_a_held_out_write_and_its_record(tmp_path: Path) -> None:
    clean = run_study(_study(_honest), tmp_path / "clean")
    study = _study(_honest)
    note = Campaign._note_write
    writes: list[int] = []

    def crash_before_the_third_record(self: Campaign, run: str, spec: Study, record: dict) -> None:
        if _is_held_out_run(record):
            writes.append(1)
            if len(writes) == 3:
                raise KeyboardInterrupt
        note(self, run, spec, record)

    with patch.object(Campaign, "_note_write", crash_before_the_third_record), pytest.raises(KeyboardInterrupt):
        run_study(study, campaign=tmp_path / "campaign")
    resumed = run_study(study, campaign=tmp_path / "campaign")
    assert (resumed.verdict, resumed.reason) == (clean.verdict, clean.reason)
    assert resumed.ledger_path.read_bytes() == clean.ledger_path.read_bytes()
    held_out = [record for record in Ledger.open(resumed.ledger_path).events("run") if _is_held_out_run(record)]
    recorded = Ledger.open(tmp_path / "campaign" / "campaign.jsonl").events("record")
    assert len([entry for entry in recorded if entry["payload"]["event"] == "run"]) == len(held_out)


def test_a_study_killed_at_screen_leaves_the_held_out_items_free(tmp_path: Path) -> None:
    def killed(candidate: float, context: RunContext) -> dict[str, float]:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_study(_study(killed), campaign=tmp_path)
    splits: list[str] = []

    def honest(candidate: float, context: RunContext) -> dict[str, float]:
        splits.append(context.split.name)
        return _honest(candidate, context)

    base = _study(honest)
    looser = replace(base, name="v2", claim=replace(base.claim, alpha=0.2))
    result = run_study(looser, campaign=tmp_path)
    assert result.verdict is not Verdict.INADMISSIBLE
    assert "held-out" in splits


@pytest.mark.parametrize("name", ["held-out", "test"])
def test_a_campaign_refuses_a_cut_of_one_held_out_run_under_any_split_name(tmp_path: Path, name: str) -> None:
    calls: list[int] = []

    def evaluator(candidate: float, context: RunContext) -> dict[str, float]:
        calls.append(1)
        noise = random.Random(f"{context.seed}-{context.arm.name}-{context.rung.label}").gauss(0.0, 0.02)
        return {"score": 0.6 + noise + (candidate * 0.08 if context.split.name == "dev" else 0.0)}

    study = replace(_study(evaluator), splits=Splits(dev=Split("dev", DEV), held_out=Split(name, HELD_OUT)))
    write = Ledger.write

    def stop_after_one_held_out_run(self: Ledger, record: dict, line: str) -> dict:
        written = write(self, record, line)
        if record["event"] == "run" and record["payload"].get("split") == name:
            raise KeyboardInterrupt
        return written

    with patch.object(Ledger, "write", stop_after_one_held_out_run), pytest.raises(KeyboardInterrupt):
        run_study(study, campaign=tmp_path)
    ledger_file = tmp_path / study.spec_hash()[:12] / "ledger.jsonl"
    lines = ledger_file.read_text(encoding="utf-8").splitlines(keepends=True)
    ledger_file.write_text("".join(lines[:-1]), encoding="utf-8")
    calls.clear()

    refused = run_study(study, campaign=tmp_path)
    assert refused.verdict is Verdict.INADMISSIBLE
    assert "no longer holds" in refused.reason
    assert calls == []


@pytest.mark.parametrize(
    "entry", ["run_study", "run_study_in_campaign", "open_confirm_split", "register_study", "run_on_ledger"]
)
def test_a_second_process_on_a_run_directory_is_refused_at_once(tmp_path: Path, entry: str) -> None:
    fcntl = pytest.importorskip("fcntl")
    study = _study(_honest)
    root = tmp_path / study.spec_hash()[:12] if entry == "run_study_in_campaign" else tmp_path / "run"
    root.mkdir(parents=True)
    calls = {
        "run_study": lambda: run_study(study, root),
        "run_study_in_campaign": lambda: run_study(study, campaign=tmp_path),
        "open_confirm_split": lambda: open_confirm_split(study, root),
        "register_study": lambda: register_study(study, root),
        "run_on_ledger": lambda: run_on_ledger(study, Ledger.open(root / "ledger.jsonl"), root),
    }
    with (root / "ledger.jsonl").open("a", encoding="utf-8") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="another process is running this study"):
            calls[entry]()
    assert (root / "ledger.jsonl").read_bytes() == b""


def test_a_study_that_fails_its_spec_check_before_opening_leaves_no_claim(tmp_path: Path) -> None:
    study = _study(_honest)
    changed = (None, "spec hash changed after registration")
    with patch("gepa.oa.study.runner.spec_change", return_value=changed):
        first = run_study(study, campaign=tmp_path)
    assert first.verdict is Verdict.INADMISSIBLE
    assert Ledger.open(tmp_path / "campaign.jsonl").events("opening_started") == []

    splits: list[str] = []

    def honest(candidate: float, context: RunContext) -> dict[str, float]:
        splits.append(context.split.name)
        return _honest(candidate, context)

    base = _study(honest)
    looser = replace(base, name="v2", claim=replace(base.claim, alpha=0.2))
    second = run_study(looser, campaign=tmp_path)
    assert second.verdict is not Verdict.INADMISSIBLE
    assert "held-out" in splits
