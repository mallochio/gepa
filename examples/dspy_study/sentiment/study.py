"""Does BootstrapFewShot beat the uncompiled program on SST-2?

The program is the classification tutorial program: one predictor that maps a
sentence to positive or negative. The metric is exact match after normalizing
the label. The treatment compiles with ``dspy.BootstrapFewShot``; the baseline
is the uncompiled program.

The default endpoint is a local Qwen2.5-0.5B-Instruct server started by this
script. Set ``DSPY_STUDY_API_BASE`` and optionally ``DSPY_STUDY_LM`` and
``DSPY_STUDY_API_KEY`` to use a hosted OpenAI-compatible model instead.
"""

from __future__ import annotations

import argparse
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import datasets
import dspy

from gepa.adapters.dspy_study import Arm, Claim, Ladder, Split, Splits, Study, run_study
from gepa.oa.study import Rung

STUDY_NAME = "sst2-bootstrap-fewshot-sized"
HYPOTHESIS = (
    "Compiling sentence -> sentiment with BootstrapFewShot raises exact-match accuracy "
    "over the uncompiled program on SST-2; the study is built to detect a gain of 10 points."
)
WHY = "Tells whether compiling with BootstrapFewShot is worth its model calls for this small local classifier."
POPULATION = (
    "Movie-review sentences from SST-2: 60 labeled validation sentences to compile from, and "
    "670 development and 670 held-out sentences from the SST-2 train split."
)
TRAIN_SIZE = 60
DEV_SIZE = 670
HELD_OUT_SIZE = 670
SCREEN_SIZE = 200
SEEDS = 10
FIRST_SEED = 2000
DATA_SEED = 11
_UNUSED_ENDPOINT = "http://127.0.0.1:9/v1"


class Sentiment(dspy.Signature):
    """Classify the sentiment of the sentence as positive or negative."""

    sentence: str = dspy.InputField()
    sentiment: str = dspy.OutputField(desc="positive or negative")


def _label(value: Any) -> str:
    """Return the positive or negative word found in a model answer."""
    text = str(value).lower()
    if "negative" in text:
        return "negative"
    if "positive" in text:
        return "positive"
    return text.strip()


def sentiment_match(gold: dspy.Example, pred: dspy.Prediction, trace: Any = None) -> bool:
    """Return whether the normalized predicted label matches the gold label."""
    del trace
    return _label(getattr(pred, "sentiment", "")) == gold.sentiment


def _example(row: dict[str, Any]) -> dspy.Example:
    """Turn one SST-2 row into a DSPy example."""
    label = "positive" if row["label"] == 1 else "negative"
    return dspy.Example(sentence=row["sentence"], sentiment=label).with_inputs("sentence")


def _data() -> tuple[list[dspy.Example], list[dspy.Example], list[dspy.Example]]:
    """Return the same SST-2 training examples and a larger, disjoint evaluation set.

    Training keeps the 60 validation examples shuffled with seed 7, so this study
    changes only the evaluation sample. The 670 development and 670 held-out
    sentences come from the SST-2 train split, shuffled with seed 11, after
    dropping every sentence an earlier run used and every training sentence.
    """
    validation_rows = list(datasets.load_dataset("stanfordnlp/sst2", split="validation"))
    random.Random(7).shuffle(validation_rows)
    training_rows = validation_rows[:TRAIN_SIZE]
    seen = {row["sentence"] for row in validation_rows[: TRAIN_SIZE + 2 * 24]}
    pool = [row for row in datasets.load_dataset("stanfordnlp/sst2", split="train") if row["sentence"] not in seen]
    random.Random(DATA_SEED).shuffle(pool)
    rows = pool[: DEV_SIZE + HELD_OUT_SIZE]
    items = [_example(row) for row in rows]
    return (
        [_example(row) for row in training_rows],
        items[:DEV_SIZE],
        items[DEV_SIZE:],
    )


def _treatment() -> Arm:
    """Return the BootstrapFewShot arm and what it changes."""
    return Arm(
        "fewshot",
        dspy.BootstrapFewShot(metric=sentiment_match, max_bootstrapped_demos=4, max_labeled_demos=4, max_rounds=1),
        change="Compiles the program with BootstrapFewShot: up to 4 labeled and 4 bootstrapped demonstrations.",
    )


def build_study() -> Study:
    """Return the frozen SST-2 study sized for 80% power at an item SD of 0.65.

    The scale rung was dropped and the screen scores a 200-item development
    subset, which ``study.check()`` counts, to keep the run near six hours on
    the two-core machine. The confirm rung scores all 670 held-out sentences.
    A rung's cost is every seed's cost: both arms on each item, plus 8 compile
    calls, times the seed count.
    """
    train, dev, held_out = _data()
    ladder = Ladder(
        rungs=(
            Rung("screen", 30.0, SCREEN_SIZE, SEEDS, SEEDS * (2 * SCREEN_SIZE + 8), "screen"),
            Rung("confirm", 60.0, HELD_OUT_SIZE, SEEDS, SEEDS * (2 * HELD_OUT_SIZE + 8), "confirm"),
        ),
        first_seed=FIRST_SEED,
    )
    return Study(
        name=STUDY_NAME,
        hypothesis=HYPOTHESIS,
        why=WHY,
        population=POPULATION,
        program=dspy.Predict(Sentiment),
        metric=sentiment_match,
        train=train,
        splits=Splits(dev=Split("dev", dev), held_out=Split("held-out", held_out)),
        baseline=Arm("uncompiled", change="Nothing; the program runs with no demonstrations."),
        treatment=_treatment(),
        claim=Claim(
            metric="score",
            direction="higher",
            smallest_effect=0.1,
            expected_seed_sd=0.06,
            expected_item_sd=0.65,
        ),
        ladder=ladder,
    )


def _free_port() -> int:
    """Return an unused local port."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_server(base_url: str, timeout: float = 180.0) -> None:
    """Wait until the local model endpoint answers, or raise with the install hint."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _ready(base_url):
            return
        time.sleep(1.0)
    raise RuntimeError(
        "local model server did not start; install examples/dspy_study/sentiment/requirements.txt "
        "or set DSPY_STUDY_API_BASE to an OpenAI-compatible endpoint"
    )


def _ready(base_url: str) -> bool:
    """Return whether the model endpoint answers its model list request."""
    try:
        with urlopen(f"{base_url}/models", timeout=2) as response:
            return response.status == 200
    except (URLError, OSError):
        return False


def _start_local_model() -> tuple[subprocess.Popen[bytes], str]:
    """Start the bundled local model server and return it with its base URL."""
    port = _free_port()
    command = [sys.executable, str(Path(__file__).with_name("serve.py")), "--port", str(port)]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base_url = f"http://127.0.0.1:{port}/v1"
    try:
        _wait_for_server(base_url)
    except Exception:
        process.terminate()
        process.wait(timeout=30)
        raise
    return process, base_url


def _endpoint() -> tuple[subprocess.Popen[bytes] | None, str]:
    """Return the configured endpoint and the server process when this script owns it."""
    base_url = os.environ.get("DSPY_STUDY_API_BASE")
    if base_url:
        return None, base_url.rstrip("/")
    return _start_local_model()


def _lm(base_url: str) -> dspy.LM:
    """Return the study's language model."""
    model = os.environ.get("DSPY_STUDY_LM", "openai/local")
    api_key = os.environ.get("DSPY_STUDY_API_KEY", "local")
    return dspy.LM(
        model,
        api_base=base_url,
        api_key=api_key,
        engine="litellm",
        model_type="chat",
        temperature=0.0,
        max_tokens=32,
        cache=False,
    )


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description="Run the SST-2 BootstrapFewShot study.")
    parser.add_argument("--check", action="store_true", help="print study.check() and stop")
    parser.add_argument("--no-pilot", action="store_true", help="with --check, skip the pilot; no model server starts")
    parser.add_argument("--campaign", type=Path, default=None, help="one directory for every try at this question")
    parser.add_argument("--run-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Print the dry run, or run the study in a campaign or a directory and print its summary.

    A plan with no pilot makes no model call, so it configures an endpoint that nothing listens on and starts none.
    """
    args = _parser().parse_args(argv)
    check = args.check or (args.run_dir is None and args.campaign is None)
    if check and args.no_pilot:
        dspy.configure(lm=_lm(_UNUSED_ENDPOINT), adapter=dspy.ChatAdapter())
        print(build_study().check(pilot=False))
        return 0
    server, base_url = _endpoint()
    try:
        dspy.configure(lm=_lm(base_url), adapter=dspy.ChatAdapter())
        study = build_study()
        if check:
            print(study.check())
            return 0
        print(run_study(study, args.run_dir, campaign=args.campaign).summary)
        return 0
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=30)


if __name__ == "__main__":
    raise SystemExit(main())
