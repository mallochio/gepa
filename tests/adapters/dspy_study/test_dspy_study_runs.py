"""Tests for DSPy study runs: an item that raises, the bound LM and adapter, campaigns, and the README example."""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

if importlib.util.find_spec("dspy") is not None:
    import dspy
    from dspy.utils.dummies import DummyLM

    from gepa.adapters.dspy_study import Split, Splits, Study, run_study
    from gepa.oa.study import Ledger, Verdict

if importlib.util.find_spec("dspy") is None:
    pytest.skip("DSPy is not installed", allow_module_level=True)

GOOD = {"good": {"sentiment": "positive"}, "bad": {"sentiment": "negative"}}
FLIPPED = {"good": {"sentiment": "negative"}, "bad": {"sentiment": "positive"}}


def _metric(gold: dspy.Example, pred: dspy.Prediction, trace: object = None) -> bool:
    """Return whether the predicted sentiment matches the label."""
    del trace
    return gold.sentiment == pred.sentiment


def _examples(prefix: str, count: int) -> list[dspy.Example]:
    """Return a balanced set of sentiment examples whose sentence names its label."""
    items = []
    for index in range(count):
        sentiment = "positive" if index % 2 == 0 else "negative"
        word = "good" if sentiment == "positive" else "bad"
        items.append(dspy.Example(sentence=f"{prefix} {word} {index}", sentiment=sentiment).with_inputs("sentence"))
    return items


def _study(**kwargs: object) -> Study:
    """Build a small study over the sentiment program; keyword arguments replace its program, metric, or treatment."""
    treatment = kwargs.pop("treatment", dspy.BootstrapFewShot(metric=_metric, max_bootstrapped_demos=2))
    program = kwargs.pop("program", dspy.Predict("sentence -> sentiment"))
    metric = kwargs.pop("metric", _metric)
    return Study(
        name="sentiment",
        hypothesis="Compiling the program improves sentiment accuracy.",
        program=program,
        metric=metric,
        train=_examples("train", 12),
        splits=Splits(dev=Split("dev", _examples("dev", 8)), held_out=Split("held-out", _examples("held-out", 8))),
        treatment=treatment,
        **kwargs,
    )


@pytest.mark.parametrize("failing", ["metric", "program"])
def test_an_item_that_raises_fails_the_run_and_names_the_item(tmp_path: Path, failing: str) -> None:
    class FlakyProgram(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.predict = dspy.Predict("sentence -> sentiment")

        def forward(self, sentence: str) -> dspy.Prediction:
            if sentence == "dev good 2":
                raise RuntimeError("transient program failure")
            return self.predict(sentence=sentence)

    def flaky_metric(gold: dspy.Example, pred: dspy.Prediction, trace: object = None) -> bool:
        if gold.sentence == "dev good 2":
            raise RuntimeError("transient metric failure")
        return _metric(gold, pred, trace)

    flaw = {"metric": {"metric": flaky_metric}, "program": {"program": FlakyProgram()}}[failing]
    with dspy.settings.context(lm=DummyLM(GOOD)):
        result = run_study(_study(**flaw), tmp_path)

    runs = Ledger.open(tmp_path / "ledger.jsonl").run_records().values()
    assert result.verdict is Verdict.INADMISSIBLE
    assert f"item 2 raised RuntimeError: transient {failing} failure" in result.reason
    assert any(record["status"] == "crashed" for record in runs)


def test_a_metric_error_during_compile_fails_the_run_and_names_the_training_item(tmp_path: Path) -> None:
    def flaky_metric(gold: dspy.Example, pred: dspy.Prediction, trace: object = None) -> bool:
        if gold.sentence.startswith("train") and trace is not None:
            raise RuntimeError("transient metric failure")
        return _metric(gold, pred, trace)

    with dspy.settings.context(lm=DummyLM(GOOD)):
        result = run_study(_study(metric=flaky_metric), tmp_path)

    crashed = [r for r in Ledger.open(tmp_path / "ledger.jsonl").run_records().values() if r["status"] == "crashed"]
    assert result.verdict is Verdict.INADMISSIBLE
    assert "train item 0 raised RuntimeError: transient metric failure" in result.reason
    assert crashed and crashed[0]["rung"] == "screen" and crashed[0]["split"] == "dev"


def test_a_program_error_during_compile_is_counted_and_the_run_completes(tmp_path: Path) -> None:
    class SkipsOneTrainingItem(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.predict = dspy.Predict("sentence -> sentiment")

        def forward(self, sentence: str) -> dspy.Prediction:
            if sentence == "train good 0":
                raise RuntimeError("transient program failure")
            return self.predict(sentence=sentence)

    with dspy.settings.context(lm=DummyLM(GOOD)):
        result = run_study(_study(program=SkipsOneTrainingItem()), tmp_path)

    infos = [r["info"] for r in Ledger.open(tmp_path / "ledger.jsonl").run_records().values() if r.get("info")]
    counted = [info["compile_program_errors"] for info in infos if "compile_program_errors" in info]
    assert result.verdict is not Verdict.INADMISSIBLE
    assert counted, "the failing training item must reach at least one compile"
    assert all(c["train"]["failed"] == 1 and c["train"]["attempted"] == 4 for c in counted)
    assert all(c["first"].endswith("raised RuntimeError: transient program failure") for c in counted)
    assert "compile of arm 'fewshot': program failed on 1 of 24 training items across 6 runs" in result.summary


def test_a_compile_that_hits_max_errors_fails_the_run_and_names_the_training_item(tmp_path: Path) -> None:
    class FailsEveryTrainingItem(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.predict = dspy.Predict("sentence -> sentiment")

        def forward(self, sentence: str) -> dspy.Prediction:
            if sentence.startswith("train"):
                raise RuntimeError("transient program failure")
            return self.predict(sentence=sentence)

    with dspy.settings.context(lm=DummyLM(GOOD), max_errors=2):
        result = run_study(_study(program=FailsEveryTrainingItem()), tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    assert "train item 0 raised RuntimeError: transient program failure" in result.reason


def test_a_clean_compile_writes_no_compile_error_fields(tmp_path: Path) -> None:
    with dspy.settings.context(lm=DummyLM(GOOD)):
        result = run_study(_study(), tmp_path)

    infos = [r.get("info", {}) for r in Ledger.open(tmp_path / "ledger.jsonl").run_records().values()]
    assert all("compile_program_errors" not in info for info in infos)
    assert "Compile of" not in result.summary


def test_every_call_runs_the_lm_and_adapter_the_study_was_built_with(tmp_path: Path) -> None:
    used: list[str] = []

    class SpyAdapter(dspy.ChatAdapter):
        def format(self, *args: object, **kwargs: object) -> object:
            used.append("adapter")
            return super().format(*args, **kwargs)

    with dspy.settings.context(lm=DummyLM(GOOD), adapter=dspy.ChatAdapter()):
        study = _study()
        registered = study.spec_hash()
    with dspy.settings.context(lm=DummyLM(FLIPPED), adapter=SpyAdapter()):
        run_study(study, tmp_path)

    uncompiled = [
        record["metrics"]["score"]
        for key, record in Ledger.open(tmp_path / "ledger.jsonl").run_records().items()
        if key.startswith("uncompiled|")
    ]
    assert study.spec_hash() == registered
    assert uncompiled and all(score == 1.0 for score in uncompiled)
    assert used == []


def test_run_study_forwards_campaign_to_the_specs_directory(tmp_path: Path) -> None:
    with dspy.settings.context(lm=DummyLM(GOOD)):
        study = _study()
        result = run_study(study, campaign=tmp_path / "campaign")

    assert result.verdict is Verdict.KILLED
    assert (tmp_path / "campaign" / study.spec_hash()[:12] / "ledger.jsonl").is_file()


def test_the_first_readme_example_runs_as_pasted(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[3] / "src"
    first = re.search(r"```python\n(.*?)```", (source / "gepa/adapters/dspy_study/README.md").read_text("utf-8"), re.S)
    assert first is not None
    completed = subprocess.run(
        [sys.executable, "-c", first.group(1)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(source)},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr[-2000:]
    assert "Verdict" in completed.stdout
