"""Held-out reuse: the same items under another cluster key or split name are refused, and old records still are."""

from __future__ import annotations

import random
from pathlib import Path

from gepa.oa.study import Arm, Claim, Ledger, RunContext, Split, Splits, Study, Verdict, run_study
from gepa.oa.study.preflight.core import HELD_OUT_CHECK, held_out_used_once

HELD_ROWS = tuple({"id": f"r{index}", "group": f"g{index % 4}", "text": f"second {index}"} for index in range(120, 240))
DEV_ROWS = tuple({"id": f"d{index}", "group": f"dg{index % 4}", "text": f"dev {index}"} for index in range(120))
LEGACY_DIGEST = "b777346079bd19aa3f269351febc42ddf954cf2fed18e93666f843e95ce31070"


def _keyed(candidate: float, context: RunContext) -> dict[str, float]:
    noise = random.Random(f"{context.seed}-{context.arm.name}-{context.rung.label}").gauss(0.0, 0.02)
    return {"score": 0.6 + candidate * 0.08 + noise + len(context.split.items) / 1e4}


def _keyed_study(tmp_path: Path, name: str, held_out: Split, alpha: float) -> Study:
    return Study(
        name=name,
        hypothesis="The treatment raises the score.",
        baseline=Arm("baseline", 0.0),
        treatment=Arm("treatment", 1.0),
        evaluator=_keyed,
        splits=Splits(dev=Split("dev", DEV_ROWS, "id"), held_out=held_out),
        claim=Claim(metric="score", smallest_effect=0.05, expected_seed_sd=0.02, alpha=alpha),
        preflight=(held_out_used_once(tmp_path),),
    )


def test_held_out_used_once_ignores_the_cluster_key_and_split_name(tmp_path: Path) -> None:
    first = run_study(_keyed_study(tmp_path, "v1", Split("held-out", HELD_ROWS, "id"), 0.05), tmp_path / "v1")
    assert first.verdict is Verdict.CONFIRMED

    reused = run_study(_keyed_study(tmp_path, "v2", Split("renamed", HELD_ROWS[::-1], "group"), 0.2), tmp_path / "v2")
    assert reused.verdict is Verdict.INADMISSIBLE
    assert "held-out split used once" in reused.reason


def test_held_out_used_once_still_refuses_a_ledger_the_old_guard_wrote(tmp_path: Path) -> None:
    """Before the content-only change the guard wrote LEGACY_DIGEST, the key-based digest of HELD_ROWS keyed by id."""
    old = Ledger.open(tmp_path / "old" / "ledger.jsonl")
    old.append("registration", {"spec_hash": "an-older-spec", "name": "old"})
    detail = f"no other spec opened held-out items {LEGACY_DIGEST} under {tmp_path}"
    old.append("preflight", {"check": HELD_OUT_CHECK, "passed": True, "detail": detail})
    old.append("sealed_open", {"split": "confirm", "fingerprint": "an-older-split", "rung": "confirm"})

    result = run_study(_keyed_study(tmp_path, "v2", Split("held-out", HELD_ROWS, "id"), 0.2), tmp_path / "v2")
    assert result.verdict is Verdict.INADMISSIBLE
    assert "held-out split used once" in result.reason
