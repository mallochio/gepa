"""A lead's brief and its variants, and an outside referee that keeps the held-out items."""

from __future__ import annotations

import random
import statistics
from dataclasses import replace
from pathlib import Path

import pytest

from gepa.oa.study import (
    Arm,
    Brief,
    BriefHoldError,
    Claim,
    Referee,
    RefereeError,
    RunContext,
    Split,
    Splits,
    Study,
    Verdict,
    run_study,
    serve_referee,
)
from gepa.oa.study.ledger import Ledger

DEV = tuple(f"d{index}" for index in range(120))
HELD_OUT = tuple(f"h{index}" for index in range(120))


def _evaluate(candidate: dict[str, float], context: RunContext) -> dict[str, float]:
    """Score the items handed in; a candidate's lift is its true effect on both splits."""
    noise = random.Random(f"{context.seed}-{context.arm.name}-{context.rung.label}").gauss(0.0, 0.01)
    difficulty = statistics.fmean(int(item[1:]) % 7 for item in context.split.items) / 100
    return {"score": 0.6 - difficulty + candidate["lift"] + noise}


def _study(held_out=None) -> Study:
    return Study(
        name="lift",
        hypothesis="A lift of 0.1 raises the score.",
        baseline=Arm("baseline", {"lift": 0.0, "steps": 5}),
        treatment=Arm("first", {"lift": 0.1, "steps": 5}),
        evaluator=_evaluate,
        splits=Splits(dev=Split("dev", DEV), held_out=held_out or Split("held-out", HELD_OUT)),
        claim=Claim(metric="score", smallest_effect=0.05, expected_seed_sd=0.02),
    )


def _approved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **options) -> Brief:
    brief = Brief(study=_study(), campaign=tmp_path, fixed={"steps": 5}, drafted_by="lead agent", **options)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: prompt.split("(")[1][:8])
    brief.approve(by="Ana")
    return brief


def test_a_draft_brief_holds_its_variants_and_only_a_person_at_a_terminal_approves_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    brief = Brief(study=_study(), campaign=tmp_path, drafted_by="lead agent")
    study = brief.variant(Arm("big", {"lift": 0.2, "steps": 5}), reason="more lift", kill_if="no gain at screen")
    with pytest.raises(BriefHoldError, match="draft"):
        run_study(study)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(PermissionError, match="agent approval is not supported"):
        brief.approve(by="an agent")
    assert brief.approved_by is None
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "wrong")
    with pytest.raises(PermissionError, match="does not match"):
        brief.approve(by="Ana")
    monkeypatch.setattr("builtins.input", lambda prompt: prompt.split("(")[1][:8])
    brief.approve(by="Ana")
    assert brief.approved_by == "Ana"
    assert "Drafted by lead agent. Approved and frozen by Ana." in brief.sheet()
    changed = replace(brief, breadth=2)
    with pytest.raises(ValueError, match="already holds the approved brief"):
        changed.approve(by="Ana")


def test_a_variant_may_change_only_the_open_settings_of_its_treatment(tmp_path: Path, monkeypatch) -> None:
    brief = _approved(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="fixes steps at 5"):
        brief.variant(Arm("long", {"lift": 0.1, "steps": 9}), reason="more steps", kill_if="no gain")
    study = brief.variant(Arm("big", {"lift": 0.2, "steps": 5}), reason="more lift", kill_if="no gain")
    with pytest.raises(ValueError, match="changes claim"):
        replace(study, claim=replace(study.claim, smallest_effect=0.08))
    with pytest.raises(ValueError, match="kill_if"):
        brief.variant(Arm("x", {"lift": 0.2, "steps": 5}), reason="more lift", kill_if=" ")
    with pytest.raises(ValueError, match="only variants"):
        run_study(_study(), campaign=tmp_path)
    assert _study().spec_hash() != study.spec_hash()


def test_breadth_holds_scaling_and_only_the_promoted_variant_opens_the_held_out_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    brief = _approved(tmp_path, monkeypatch, breadth=2)
    big = brief.variant(Arm("big", {"lift": 0.2, "steps": 5}), reason="more lift", kill_if="no gain at screen")
    with pytest.raises(BriefHoldError, match="1 of the brief's 2 different ideas"):
        run_study(big)
    none = brief.variant(Arm("none", {"lift": 0.0, "steps": 5}), reason="a control", kill_if="any gain at screen")
    assert run_study(none).verdict is Verdict.KILLED
    brief.learned(none, "no lift, no gain: the evaluator is not rewarding the arm name")
    with pytest.raises(BriefHoldError, match="promoted variant"):
        run_study(big)
    with pytest.raises(ValueError, match="scale rung passed"):
        brief.promote(none, by="researcher 2")
    brief.promote(big, by="researcher 1")
    assert run_study(big).verdict is Verdict.CONFIRMED
    sheet = brief.sheet()
    assert "| big | more lift | no gain at screen | confirm: confirm" in sheet
    assert "**none:** no lift, no gain" in sheet
    assert "Promoted to the held-out data: **big**, by researcher 1." in sheet
    first = brief.variant(brief.study.treatment, reason="the lead's idea", kill_if="no gain at screen")
    assert run_study(first).verdict is Verdict.INADMISSIBLE
    assert "already opened these held-out items" in run_study(first).reason


def test_the_budget_covers_every_variant_in_the_campaign(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    brief = _approved(tmp_path, monkeypatch, budget=9.0)
    big = brief.variant(Arm("big", {"lift": 0.2, "steps": 5}), reason="more lift", kill_if="no gain")
    huge = brief.variant(Arm("huge", {"lift": 0.3, "steps": 5}), reason="even more", kill_if="no gain")
    with pytest.raises(BriefHoldError, match="promoted"):
        run_study(big)
    result = run_study(huge)
    assert result.verdict is Verdict.UNAFFORDABLE
    assert "over its budget 9" in result.reason


def test_a_referee_keeps_the_held_out_items_and_releases_them_to_one_spec(tmp_path: Path) -> None:
    server = serve_referee(HELD_OUT, record=tmp_path / "referee.jsonl")
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        study = _study(Referee(url))
        with pytest.raises(RefereeError, match="with the referee"):
            _ = study.splits.held_out.items
        assert run_study(study, tmp_path / "first").verdict is Verdict.CONFIRMED
        other = replace(_study(Referee(url)), name="lift-again")
        result = run_study(other, tmp_path / "second")
        assert result.verdict is Verdict.INADMISSIBLE
        assert "released to spec" in result.reason
        events = [entry["event"] for entry in Ledger.open(tmp_path / "referee.jsonl").entries]
        assert events == ["release", "refused"]
    finally:
        server.shutdown()


def test_a_development_item_the_referee_holds_is_refused_by_its_hash(tmp_path: Path) -> None:
    server = serve_referee((*HELD_OUT[:119], "d3"), record=tmp_path / "referee.jsonl")
    try:
        with pytest.raises(ValueError, match="overlap"):
            _study(Referee(f"http://127.0.0.1:{server.server_address[1]}"))
    finally:
        server.shutdown()
