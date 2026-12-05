"""The recorded SST-2 study, replayed under the rule that counts seeds and items.

The committed ledger of the recorded run has per-seed scores only. A rerun of the same registered plan on the
same local model reproduced every one of its 36 per-run scores and also recorded one score per sentence. These
tests replay that rerun through the real runner with ``Claim(covers="seeds_and_items")``.

The rerun's ledger holds each run's item scores as a list in split order, which is how the DSPy layer recorded
them then: it scored the split in order on one thread. The replay keys each score by that position, which is the
item id the DSPy layer records now.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from gepa.oa.study import Arm, Claim, EvaluationResult, Ladder, Rung, RunContext, Split, Splits, Study, Verdict, run_study

_RESULTS = Path(__file__).resolve().parents[3] / "examples" / "dspy_study" / "sentiment" / "results"
_RUNGS = (("screen", 20.0), ("scale", 40.0), ("confirm", 60.0))


def _runs(name: str) -> dict[str, dict[str, Any]]:
    """Return a committed ledger's counted runs by their arm, rung, and seed key."""
    records = [json.loads(line) for line in (_RESULTS / name).read_text(encoding="utf-8").splitlines()]
    return {
        record["payload"]["key"]: record["payload"]
        for record in records
        if record["event"] == "run" and record["payload"]["status"] == "counted"
    }


def _replay(covers: str, tmp_path: Path) -> Any:
    """Run the SST-2 plan through the real runner, answering every run from the rerun's ledger."""
    runs = _runs("rerun-with-item-scores-ledger.jsonl")

    def recorded(candidate: str, context: RunContext) -> EvaluationResult:
        """Return the score and per-sentence scores the rerun recorded for this arm, rung, and seed."""
        run = runs[f"{candidate}|{context.rung.label}|{context.seed}"]
        return EvaluationResult(metrics=run["metrics"], info={"item_scores": dict(enumerate(run["info"]["item_scores"]))})

    study = Study(
        name="sst2-replay",
        hypothesis="BootstrapFewShot raises exact-match accuracy over the uncompiled program on SST-2.",
        baseline=Arm("uncompiled", "uncompiled"),
        treatment=Arm("fewshot", "fewshot"),
        evaluator=recorded,
        splits=Splits(Split("dev", tuple(range(24))), Split("held-out", tuple(range(24, 48)))),
        claim=Claim(smallest_effect=0.1, expected_seed_sd=0.06, covers=covers),
        ladder=Ladder(rungs=tuple(Rung(label, scale, 24, 6, 300.0, label) for label, scale in _RUNGS), first_seed=1000),
    )
    return run_study(study, tmp_path)


def test_the_rerun_reproduces_every_recorded_per_run_score() -> None:
    recorded = _runs("final-ledger.jsonl")
    rerun = _runs("rerun-with-item-scores-ledger.jsonl")

    assert len(recorded) == 36 and set(recorded) == set(rerun)
    for key, run in recorded.items():
        assert rerun[key]["metrics"]["score"] == pytest.approx(run["metrics"]["score"], abs=1e-12)
        assert len(rerun[key]["info"]["item_scores"]) == 24


def test_sst2_is_still_confirmed_when_the_verdict_counts_seeds_and_items(tmp_path: Path) -> None:
    """The lower bound falls from +0.3074 across seeds to +0.0566 across seeds and the 24 held-out sentences."""
    result = _replay("seeds_and_items", tmp_path)

    assert result.verdict is Verdict.CONFIRMED
    assert "counting seeds and the choice of 24 items (+0.0566 to +0.6240)" in result.reason
    assert "effect +0.3403 (95% CI +0.3074 to +0.3732); confirm" in result.summary
    assert "this interval decided the verdict" in result.summary
    assert "the baseline got 50% of these items right" in result.summary
    assert "Item warning" not in result.summary


def test_the_seed_only_replay_matches_the_recorded_verdict(tmp_path: Path) -> None:
    result = _replay("seeds", tmp_path)

    assert result.verdict is Verdict.CONFIRMED
    assert result.reason == "confirm lower bound excludes zero"
