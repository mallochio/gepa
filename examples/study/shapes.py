"""Four task shapes written against the same Study API."""

from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from gepa.oa.study import Arm, Claim, Split, Splits, Study, run_study

TASK_SHAPES = ("eval_only", "classifier", "lm", "finetune")

TEXTS = (
    "the quick brown fox jumps over the lazy dog",
    "a small model learns a simple pattern from short text",
    "calibration measures whether confidence matches accuracy",
    "language models predict the next token in a sequence",
)


@dataclass(frozen=True)
class Item:
    """One synthetic example shared by the task shapes."""

    id: int
    x: float
    y: int
    cluster: str
    text: str


def _items() -> tuple[Item, ...]:
    """Return the deterministic synthetic examples."""
    generator = random.Random(7)
    items = []
    for index in range(48):
        x = generator.gauss(0.0, 1.0)
        items.append(Item(index, x, int(x + generator.gauss(0.0, 0.6) > 0), f"doc-{index}", TEXTS[index % len(TEXTS)]))
    return tuple(items)


def _splits() -> Splits:
    """Return disjoint development and held-out splits."""
    items = _items()
    return Splits(
        dev=Split("dev", items[:12], cluster_key="id"),
        held_out=Split("held-out", items[12:24], cluster_key="id"),
    )


def _accuracy(prediction: list[int], labels: list[int]) -> float:
    """Return the fraction of correct binary predictions."""
    return sum(int(pred == label) for pred, label in zip(prediction, labels, strict=True)) / len(labels)


def eval_only(candidate: dict[str, float], context: Any) -> dict[str, float]:
    """Score two fixed decision rules without training."""
    items = context.split.items
    predictions = [int(item.x + candidate["offset"] > 0) for item in items]
    return {"score": _accuracy(predictions, [item.y for item in items])}


def classifier(candidate: dict[str, float], context: Any) -> dict[str, float]:
    """Train a one-parameter threshold classifier on the fit split."""
    items = _items()[:24]
    threshold = float(candidate.get("start", 0.0))
    for _ in range(int(candidate["steps"])):
        for item in items:
            prediction = int(item.x > threshold)
            threshold -= float(candidate["lr"]) * (prediction - item.y)
    predictions = [int(item.x > threshold) for item in context.split.items]
    return {"score": _accuracy(predictions, [item.y for item in context.split.items]), "threshold": threshold}


def _bigram(corpus: str) -> defaultdict[str, Counter[str]]:
    """Count character bigrams in a corpus."""
    counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for left, right in zip(corpus, corpus[1:], strict=False):
        counts[left][right] += 1
    return counts


def language_model(candidate: dict[str, float], context: Any) -> dict[str, float]:
    """Train a character bigram language model and score next-character accuracy."""
    corpus = " ".join(_items()[index].text for index in range(24))
    counts = _bigram(corpus)
    smoothing = float(candidate["smoothing"])
    correct = 0
    total = 0
    for item in context.split.items:
        for left, right in zip(item.text, item.text[1:], strict=False):
            row = counts.get(left, {})
            predicted = max(row, key=lambda char: row[char]) if row and smoothing == 0 else left
            correct += int(predicted == right)
            total += 1
    return {"score": correct / max(total, 1), "characters": float(total)}


def finetune(candidate: dict[str, float], context: Any) -> dict[str, float]:
    """Fine-tune a prior threshold on the fit split, then score the held-out split."""
    threshold = float(candidate.get("start", 0.0))
    items = _items()[:24]
    for _ in range(int(candidate["epochs"])):
        for item in items:
            prediction = int(item.x > threshold)
            threshold -= float(candidate["lr"]) * (prediction - item.y)
    predictions = [int(item.x > threshold) for item in context.split.items]
    return {"score": _accuracy(predictions, [item.y for item in context.split.items]), "threshold": threshold}


def _shapes() -> dict[str, tuple[Callable[[dict[str, Any], Any], dict[str, float]], dict[str, Any], dict[str, Any]]]:
    """Return the evaluator and two candidates for every task shape."""
    return {
        "eval_only": (eval_only, {"offset": -0.8}, {"offset": 0.0}),
        "classifier": (classifier, {"steps": 1, "lr": 0.02, "start": 1.5}, {"steps": 1, "lr": 0.01, "start": 0.0}),
        "lm": (language_model, {"smoothing": 1.0}, {"smoothing": 0.0}),
        "finetune": (finetune, {"epochs": 0, "lr": 0.1, "start": 1.5}, {"epochs": 1, "lr": 0.01, "start": 0.0}),
    }


def build_study(shape: str) -> Study:
    """Return one Study for a named task shape."""
    evaluator, baseline, treatment = _shapes()[shape]
    return Study(
        name=f"shape-{shape}",
        hypothesis=f"The treatment improves the score for the {shape} shape.",
        baseline=Arm("baseline", baseline),
        treatment=Arm("treatment", treatment),
        evaluator=evaluator,
        splits=_splits(),
        claim=Claim(metric="score", smallest_effect=0.02, expected_seed_sd=0.015),
    )


def main(argv: list[str] | None = None) -> int:
    """Run one shape or all four and print each verdict."""
    parser = argparse.ArgumentParser(description="Run the Gauntlet task-shape examples.")
    parser.add_argument("--shape", choices=(*TASK_SHAPES, "all"), default="all")
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).with_name("runs"))
    args = parser.parse_args(argv)
    names = TASK_SHAPES if args.shape == "all" else (args.shape,)
    for name in names:
        result = run_study(build_study(name), args.run_dir / name)
        print(f"{name}: {result.verdict.value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
