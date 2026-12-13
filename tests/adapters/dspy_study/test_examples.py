"""Tests for the DSPy starters: the SST-2 plan's rung costs and launch, and the offline starter."""

from __future__ import annotations

import importlib.util
from collections.abc import Iterator
from pathlib import Path

import pytest

if importlib.util.find_spec("dspy") is not None:
    import dspy

    from examples.dspy_study import offline
    from examples.dspy_study.sentiment import study as sst2
    from gepa.oa.study import Verdict

if importlib.util.find_spec("dspy") is None:
    pytest.skip("DSPy is not installed", allow_module_level=True)


@pytest.fixture
def settings_restored() -> Iterator[None]:
    """Restore the process-wide DSPy LM and adapter after a starter configures them."""
    lm, adapter = dspy.settings.lm, dspy.settings.adapter
    yield
    dspy.configure(lm=lm, adapter=adapter)


@pytest.fixture
def sst2_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the SST-2 download with rows of the same sizes, so the plan builds offline."""

    def rows(prefix: str, count: int) -> list[dspy.Example]:
        return [
            dspy.Example(sentence=f"{prefix} {index}", sentiment="positive" if index % 2 else "negative").with_inputs(
                "sentence"
            )
            for index in range(count)
        ]

    data = (rows("train", sst2.TRAIN_SIZE), rows("dev", sst2.DEV_SIZE), rows("held", sst2.HELD_OUT_SIZE))
    monkeypatch.setattr(sst2, "_data", lambda: data)


def test_sst2_rung_costs_count_every_seed(settings_restored: None, sst2_rows: None) -> None:
    dspy.configure(lm=sst2._lm("http://127.0.0.1:9/v1"), adapter=dspy.ChatAdapter())
    rungs = {rung.label: rung for rung in sst2.build_study().ladder.rungs}

    assert rungs["screen"].seeds == 10
    assert rungs["screen"].cost == 4080
    assert rungs["confirm"].cost == 13480


def test_sst2_plan_only_check_does_not_start_the_local_model(
    settings_restored: None, sst2_rows: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("DSPY_STUDY_API_BASE", raising=False)

    def start_server() -> None:
        raise AssertionError("--check --no-pilot must not start the local model")

    monkeypatch.setattr(sst2, "_start_local_model", start_server)

    assert sst2.main(["--check", "--no-pilot"]) == 0
    assert "cost 4080" in capsys.readouterr().out


def test_offline_starter_runs_in_a_campaign(settings_restored: None, tmp_path: Path) -> None:
    assert offline.main(["--campaign", str(tmp_path / "campaign")]) == 0

    study = offline.build_study()
    ledger = tmp_path / "campaign" / study.spec_hash()[:12] / "ledger.jsonl"
    assert ledger.is_file()
    assert Verdict.KILLED.value in ledger.read_text(encoding="utf-8")


def test_offline_check_warns_without_offering_a_coverage_the_layer_forbids(
    settings_restored: None, capsys: pytest.CaptureFixture[str]
) -> None:
    """The stub baseline is right on every item; a DSPy study cannot choose seed-only coverage."""
    assert offline.main(["--check"]) == 0
    out = capsys.readouterr().out

    assert "    warning: Before registering, choose a larger fresh held-out set. With right-or-wrong scores" in out
    assert "covers" not in out
