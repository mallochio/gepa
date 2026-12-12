"""Tests for the DSPy study layer, using DSPy's dummy language model."""

from __future__ import annotations

import importlib.util
import inspect
import statistics
from pathlib import Path

import pytest

if importlib.util.find_spec("dspy") is not None:
    import dspy
    from dspy.utils.dummies import DummyLM

    from gepa.adapters.dspy_study import (
        Arm,
        Claim,
        Guard,
        Split,
        Splits,
        Study,
        Verdict,
        adapt_metric,
        run_study,
    )
    from gepa.oa.study import Ledger

if importlib.util.find_spec("dspy") is None:
    pytest.skip("DSPy is not installed", allow_module_level=True)


def _metric(gold: dspy.Example, pred: dspy.Prediction, trace: object = None) -> bool:
    """Return whether the predicted sentiment matches the label."""
    del trace
    return gold.sentiment == pred.sentiment


def _examples(prefix: str, count: int) -> list[dspy.Example]:
    """Return a balanced set of sentiment examples."""
    items = []
    for index in range(count):
        sentiment = "positive" if index % 2 == 0 else "negative"
        word = "good" if sentiment == "positive" else "bad"
        items.append(dspy.Example(sentence=f"{prefix} {word} {index}", sentiment=sentiment).with_inputs("sentence"))
    return items


def _lm() -> DummyLM:
    """Return a dummy model that reads the sentiment word from the sentence."""
    return DummyLM({"good": {"sentiment": "positive"}, "bad": {"sentiment": "negative"}})


def _study(train: list[dspy.Example] | None = None, dev: list[dspy.Example] | None = None, **kwargs: object) -> Study:
    """Build a small study over the sentiment program."""
    treatment = kwargs.pop("treatment", dspy.BootstrapFewShot(metric=_metric, max_bootstrapped_demos=2))
    return Study(
        name="sentiment",
        hypothesis="Compiling the program improves sentiment accuracy.",
        program=dspy.Predict("sentence -> sentiment"),
        metric=_metric,
        train=train or _examples("train", 12),
        splits=Splits(
            dev=Split("dev", dev or _examples("dev", 8)),
            held_out=Split("held-out", _examples("held-out", 8)),
        ),
        treatment=treatment,
        **kwargs,
    )


def test_study_runs_to_a_ledger_verdict_with_measured_cost(tmp_path: Path) -> None:
    with dspy.settings.context(lm=_lm()):
        study = _study()
        result = run_study(study, tmp_path)
    ledger = Ledger.open(tmp_path / "ledger.jsonl")
    counted = [record for record in ledger.run_records().values() if record["status"] == "counted"]

    bound_inputs = getattr(study.core.evaluator, "study", None)
    assert getattr(bound_inputs, "splits", None) is None
    assert result.verdict is Verdict.KILLED
    assert ledger.last("verdict")["payload"]["verdict"] == "killed"
    assert counted
    assert all(record["info"]["cost"] > 0 for record in counted)
    assert ledger.spent_budget() == pytest.approx(sum(record["info"]["cost"] for record in counted))


def test_every_run_records_item_scores_and_the_summary_says_what_each_interval_covers(tmp_path: Path) -> None:
    with dspy.settings.context(lm=_lm()):
        result = run_study(_study(), tmp_path)
    counted = [record for record in Ledger.open(tmp_path / "ledger.jsonl").run_records().values()]

    for record in counted:
        scores = record["info"]["item_scores"]
        assert list(scores) == ["0", "1", "2", "3", "4", "5"]
        assert statistics.fmean(scores.values()) == pytest.approx(record["metrics"]["score"], abs=1e-4)
    assert "seed-to-seed variation on the evaluation items that" in result.summary
    assert "also counting the choice of its 6 items" in result.summary
    assert "the baseline got " in result.summary and " of these items right" in result.summary
    assert "a first screen kills only when this interval's upper bound is below smallest_effect" in result.summary


def test_a_dspy_claim_always_covers_seeds_and_items_and_check_plans_with_the_held_out_items() -> None:
    with dspy.settings.context(lm=_lm()):
        study = _study(claim=Claim(smallest_effect=0.05, expected_seed_sd=0.03))
        text = str(study.check(pilot=False))

    assert study.claim.covers == "seeds_and_items"
    assert study.core.spec_payload()["claim"]["covers"] == "seeds_and_items"
    assert "CONFIRMED and REFUTED are decided by the interval that counts both seeds and the choice" in text
    assert "the confirm test counts seeds and the choice of its 6 held-out items" in text
    assert "more seeds cannot reach 80% power" in text
    assert "held-out items and as many development items" in text


def test_check_explains_what_a_rung_means() -> None:
    with dspy.settings.context(lm=_lm()):
        text = str(_study().check(pilot=False))

    assert "scale = training examples" in text
    assert "model calls for compile plus evaluation" in text


def test_why_population_and_arm_change_are_optional_and_enter_the_spec_only_when_set() -> None:
    with dspy.settings.context(lm=_lm()):
        plain = _study()
        stated = _study(
            why="Does few-shot help?", population="Dev sentences.", baseline=Arm("uncompiled", change="None.")
        )
        reworded = _study(
            why="Does few-shot help a little?", population="Dev sentences.", baseline=Arm("uncompiled", change="None.")
        )

    assert "why" not in plain.spec_payload() and "population" not in plain.spec_payload()
    assert "change" not in plain.core.baseline.payload()
    assert stated.spec_payload()["why"] == "Does few-shot help?"
    assert stated.spec_payload()["population"] == "Dev sentences."
    assert stated.core.baseline.payload()["change"] == "None."
    assert stated.spec_hash() != plain.spec_hash()
    assert reworded.spec_hash() != stated.spec_hash()


def test_check_prints_why_population_and_each_arm_change() -> None:
    with dspy.settings.context(lm=_lm()):
        study = _study(
            why="Does few-shot help?",
            population="Dev sentences.",
            baseline=Arm("uncompiled", change="No demonstrations."),
            treatment=Arm(
                "fewshot",
                dspy.BootstrapFewShot(metric=_metric, max_bootstrapped_demos=2),
                change="Adds two demonstrations.",
            ),
        )
        text = str(study.check(pilot=False))

    assert "Does few-shot help?" in text
    assert "Dev sentences." in text
    assert "uncompiled: No demonstrations." in text
    assert "fewshot: Adds two demonstrations." in text


def test_verdict_summary_prints_why_population_and_each_arm_change(tmp_path: Path) -> None:
    with dspy.settings.context(lm=_lm()):
        result = run_study(
            _study(
                why="Does few-shot help?",
                population="Dev sentences.",
                baseline=Arm("uncompiled", change="No demonstrations."),
                treatment=Arm(
                    "fewshot",
                    dspy.BootstrapFewShot(metric=_metric, max_bootstrapped_demos=2),
                    change="Adds two demonstrations.",
                ),
            ),
            tmp_path,
        )

    assert "Why this study: Does few-shot help?" in result.summary
    assert "Population: Dev sentences." in result.summary
    assert "Arms: uncompiled (No demonstrations.); fewshot (Adds two demonstrations.)" in result.summary


def test_spec_hash_tracks_optimizer_settings_but_not_object_identity() -> None:
    with dspy.settings.context(lm=_lm()):
        first = _study()
        second = _study()
        changed = _study(
            treatment=dspy.BootstrapFewShot(metric=_metric, max_bootstrapped_demos=3, max_labeled_demos=2)
        )
        registered = first.spec_hash()

    assert registered == first.spec_hash()
    assert first.spec_hash() == second.spec_hash()
    assert first.spec_hash() != changed.spec_hash()


def test_study_requires_a_configured_lm() -> None:
    with dspy.settings.context(lm=None):
        with pytest.raises(ValueError, match="configure"):
            _study()


def test_resuming_returns_the_stored_verdict_without_new_runs(tmp_path: Path) -> None:
    with dspy.settings.context(lm=_lm()):
        study = _study()
        first = run_study(study, tmp_path)
        before = len(Ledger.open(tmp_path / "ledger.jsonl").run_records())
        second = run_study(study, tmp_path)

    assert first.verdict is Verdict.KILLED
    assert second.verdict is first.verdict
    assert len(Ledger.open(tmp_path / "ledger.jsonl").run_records()) == before


def test_training_data_must_be_disjoint_from_evaluation_data() -> None:
    train = _examples("shared", 6)
    dev = _examples("dev", 6) + train[:2]

    with pytest.raises(ValueError, match="training data overlaps dev"):
        with dspy.settings.context(lm=_lm()):
            _study(train=train, dev=dev)


def test_guards_are_rejected_with_a_clear_message() -> None:
    with dspy.settings.context(lm=_lm()):
        with pytest.raises(ValueError, match="returns one metric"):
            _study(claim=Claim(metric="score", guards=(Guard("cost", 0.1),)))


def test_duplicate_arm_names_say_how_to_rename_one() -> None:
    with dspy.settings.context(lm=_lm()):
        with pytest.raises(ValueError, match="wrap one in Arm"):
            _study(baseline=dspy.BootstrapFewShot(metric=_metric))


def test_metric_accepts_two_three_and_five_arguments() -> None:
    example = dspy.Example(sentence="good", sentiment="positive").with_inputs("sentence")
    prediction = dspy.Prediction(sentiment="positive")
    two = adapt_metric(lambda gold, pred: gold.sentiment == pred.sentiment)
    three = adapt_metric(lambda gold, pred, trace: gold.sentiment == pred.sentiment)
    five = adapt_metric(lambda gold, pred, trace, pred_name, pred_trace: gold.sentiment == pred.sentiment)

    assert two(example, prediction) == 1.0
    assert three(example, prediction, trace=None) == 1.0
    assert five(example, prediction, None, None, None) == 1.0
    inspect.signature(five).bind(None, None, None, None, None)


def test_arm_can_be_named_and_rejects_a_negative_budget() -> None:
    arm = Arm("baseline")
    assert arm.uncompiled
    with pytest.raises(ValueError, match="non-negative"):
        Arm("optimizer", dspy.BootstrapFewShot(metric=_metric), calls=-1)
