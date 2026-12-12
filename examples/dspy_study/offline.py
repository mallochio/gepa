"""Does BootstrapFewShot beat the uncompiled program? A CPU study on DSPy's DummyLM, with no model server.

The sentences are generated, and the stub LM answers from each sentence's sentiment word, so the study runs
offline. Copy this file, replace ``examples``, ``metric``, and the LM with your own, and keep ``build_study`` and
``main``. Run it with DSPy installed:

    uv run --with dspy==3.5.0 --with-editable . python -m examples.dspy_study.offline --check
    uv run --with dspy==3.5.0 --with-editable . python -m examples.dspy_study.offline --campaign runs/offline
"""

from __future__ import annotations

import argparse
from pathlib import Path

import dspy
from dspy.utils.dummies import DummyLM

from gepa.adapters.dspy_study import Split, Splits, Study, run_study


def examples(prefix: str, count: int) -> list[dspy.Example]:
    """Return a balanced set of sentences whose sentiment word gives the label."""
    items = []
    for index in range(count):
        sentiment = "positive" if index % 2 == 0 else "negative"
        word = "good" if sentiment == "positive" else "bad"
        items.append(dspy.Example(sentence=f"{prefix} {word} {index}", sentiment=sentiment).with_inputs("sentence"))
    return items


def metric(gold: dspy.Example, pred: dspy.Prediction, trace: object = None) -> bool:
    """Return whether the predicted sentiment matches the label."""
    del trace
    return gold.sentiment == pred.sentiment


def build_study() -> Study:
    """Return the study. The LM must already be configured, because the spec hash includes it."""
    return Study(
        name="sentiment-fewshot-offline",
        hypothesis="BootstrapFewShot raises sentiment accuracy over the uncompiled program; "
        "the study is built to detect a gain of 5 points.",
        program=dspy.Predict("sentence -> sentiment"),
        metric=metric,
        train=examples("train", 12),
        splits=Splits(dev=Split("dev", examples("dev", 120)), held_out=Split("held-out", examples("held-out", 120))),
        treatment=dspy.BootstrapFewShot(metric=metric, max_bootstrapped_demos=2),
    )


def main(argv: list[str] | None = None) -> int:
    """Print the dry run, or run the study in a campaign or a directory and print its summary."""
    parser = argparse.ArgumentParser(description="Run the offline DSPy example study.")
    parser.add_argument("--check", action="store_true", help="print study.check() and stop")
    parser.add_argument("--campaign", type=Path, default=None, help="one directory for every try at this question")
    parser.add_argument("--run-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    dspy.configure(lm=DummyLM({"good": {"sentiment": "positive"}, "bad": {"sentiment": "negative"}}))
    study = build_study()
    if args.check or (args.run_dir is None and args.campaign is None):
        print(study.check())
        return 0
    print(run_study(study, args.run_dir, campaign=args.campaign).summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
