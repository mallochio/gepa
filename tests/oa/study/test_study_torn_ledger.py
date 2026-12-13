"""A study's own ledger killed mid-write: the incomplete last line is dropped and the resume matches a clean run."""

from __future__ import annotations

import random
import statistics
from pathlib import Path
from unittest.mock import patch

import pytest

from gepa.oa.study import Arm, Claim, Ledger, RunContext, Split, Splits, Study, Verdict, run_study

DEV = tuple(f"d{index}" for index in range(120))
HELD_OUT = tuple(f"h{index}" for index in range(120))
EFFECT = {"dev": 0.08, "held-out": 0.0}
HELD_OUT_READS: list[int] = []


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


def _count_held_out(candidate: float, context: RunContext) -> dict[str, float]:
    """Count each held-out evaluation, then score it as ``_honest`` does."""
    if context.split.name == "held-out":
        HELD_OUT_READS.append(context.seed)
    return _honest(candidate, context)


def _run_in(study: Study, root: Path, campaign: bool):
    return run_study(study, campaign=root) if campaign else run_study(study, root / "run")


def _ledger_in(study: Study, root: Path, campaign: bool) -> Path:
    folder = root / study.spec_hash()[:12] if campaign else root / "run"
    return folder / "ledger.jsonl"


def _killed_mid_write(match: str, nth: int, cut: str):
    """Return a patch that kills the process during the ``nth`` ledger write whose line contains ``match``.

    ``cut`` is ``partial`` for half the line, or ``unterminated`` for every byte except the newline.
    """
    real_store = Ledger._store
    seen: list[str] = []

    def store(self: Ledger, line: str) -> None:
        if match not in line:
            return real_store(self, line)
        seen.append(line)
        if len(seen) < nth:
            return real_store(self, line)
        data = line.encode("utf-8")
        keep = len(data) // 2 if cut == "partial" else len(data) - 1
        with self.path.open("ab", buffering=0) as handle:
            handle.write(data[:keep])
        raise KeyboardInterrupt

    return patch.object(Ledger, "_store", store)


@pytest.mark.parametrize(
    ("match", "nth", "cut", "kept"),
    [
        ('"split":"held-out"', 5, "partial", 4),
        ('"split":"held-out"', 5, "unterminated", 5),
        ('"event":"sealed_open"', 1, "partial", 0),
    ],
)
@pytest.mark.parametrize("campaign", [False, True])
def test_a_study_killed_mid_write_resumes_to_the_clean_ledger(
    tmp_path: Path, match: str, nth: int, cut: str, kept: int, campaign: bool
) -> None:
    study = _study(_count_held_out)
    HELD_OUT_READS.clear()
    clean = _run_in(study, tmp_path / "clean", campaign)
    total = len(HELD_OUT_READS)
    HELD_OUT_READS.clear()
    with _killed_mid_write(match, nth, cut), pytest.raises(KeyboardInterrupt):
        _run_in(study, tmp_path / "torn", campaign)
    HELD_OUT_READS.clear()
    resumed = _run_in(study, tmp_path / "torn", campaign)
    assert (resumed.verdict, resumed.reason) == (clean.verdict, clean.reason)
    assert len(HELD_OUT_READS) == total - kept
    assert _ledger_in(study, tmp_path / "torn", campaign).read_bytes() == (
        _ledger_in(study, tmp_path / "clean", campaign).read_bytes()
    )


def test_a_damaged_study_ledger_stops_with_repair_advice_and_writes_nothing(tmp_path: Path) -> None:
    study = _study(_honest)
    run_study(study, tmp_path / "run")
    ledger_file = tmp_path / "run" / "ledger.jsonl"
    lines = ledger_file.read_bytes().splitlines(keepends=True)
    ledger_file.write_bytes(lines[0] + b"not json\n" + b"".join(lines[1:]))
    before = ledger_file.read_bytes()
    result = run_study(study, tmp_path / "run")
    assert result.verdict is Verdict.INADMISSIBLE
    assert "ledger line 2 is not valid JSON" in result.reason
    assert "restore" in result.reason
    assert ledger_file.read_bytes() == before
