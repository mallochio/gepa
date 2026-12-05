"""The pre-registered CE versus CE+Brier calibration study."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from examples.study.calibration.checks import calibration_preflight
from examples.study.calibration.data import Dataset, get_data
from examples.study.calibration.train import train_and_evaluate
from gepa.oa.study import Arm, Claim, Guard, Ladder, Rung, Split, Splits, Study, register_study, run_study
from gepa.oa.study.preflight.core import evaluation_harness_unchanged, file_sha256

STUDY_NAME = "calibration-brier-20ng"
HYPOTHESIS = (
    "Adding a Brier auxiliary loss to cross-entropy lowers expected calibration error "
    "at equal macro F1 versus cross-entropy alone on a four-class 20 Newsgroups classifier."
)
CE = {"loss": "ce", "ce_weight": 1.0, "brier_weight": 0.0, "label_smoothing": 0.0}
CE_BRIER = {"loss": "ce_brier", "ce_weight": 1.0, "brier_weight": 0.75, "label_smoothing": 0.0}
DATA_PATH = Path(__file__).with_name("data.py")
MODEL_PATH = Path(__file__).with_name("model.py")
TRAIN_PATH = Path(__file__).with_name("train.py")
METRICS_PATH = Path(__file__).with_name("metrics.py")
CHECKS_PATH = Path(__file__).with_name("checks.py")
DATA_SHA256 = "dd110b38ab56b56f5336ee32c00ab666fd4f0fa8ea0c3ed903749c301b9deeef"
MODEL_SHA256 = "469ce43619ee3f1314e213cec051b9637c32d2ea79fd247fb15bdae10862b2de"
TRAIN_SHA256 = "2f8762d6e2552058010af538f02c31f8df9c93a23ca786f6046a9d69a1ed57d5"
METRICS_SHA256 = "7215fc6e74814e08ddd7e65fa9925273523cce77b893220d196511a8eb64bad8"
CHECKS_SHA256 = "ac13ef0962dba73a24ac5c458c5e5fc319a6279cc626607a888d55c863b9fbb6"


def _claim() -> Claim:
    """Return the frozen claim and its guard."""
    return Claim(
        metric="ece",
        direction="lower",
        smallest_effect=0.015,
        expected_seed_sd=0.012,
        alpha=0.05,
        target_power=0.8,
        guards=(Guard("macro_f1", 0.01),),
    )


def _ladder() -> Ladder:
    """Return the three-step compute ladder."""
    return Ladder(
        rungs=(
            Rung("screen-300", 300.0, 720, 10, 1.0, "screen"),
            Rung("scale-600", 600.0, 720, 10, 2.0, "scale"),
            Rung("confirm-900", 900.0, 720, 10, 4.0, "confirm"),
        ),
        first_seed=1000,
        budget=60.0,
    )


def _preflight(dataset: Dataset) -> tuple[Any, ...]:
    """Return the harness checks and the calibration preflight pack."""
    return (
        evaluation_harness_unchanged(DATA_PATH, DATA_SHA256),
        evaluation_harness_unchanged(MODEL_PATH, MODEL_SHA256),
        evaluation_harness_unchanged(TRAIN_PATH, TRAIN_SHA256),
        evaluation_harness_unchanged(METRICS_PATH, METRICS_SHA256),
        evaluation_harness_unchanged(CHECKS_PATH, CHECKS_SHA256),
        *calibration_preflight(dataset),
    )


def build_study(data: Dataset | None = None) -> Study:
    """Build the frozen study spec, loading the public data when needed."""
    dataset = data or get_data()
    return Study(
        name=STUDY_NAME,
        hypothesis=HYPOTHESIS,
        baseline=Arm("ce", CE),
        treatment=Arm("ce_brier", CE_BRIER),
        evaluator=train_and_evaluate,
        splits=Splits(
            dev=Split("dev", dataset.search, cluster_key="cluster"),
            held_out=Split("held-out", dataset.confirm, cluster_key="cluster"),
        ),
        claim=_claim(),
        ladder=_ladder(),
        preflight=_preflight(dataset),
    )


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description="Run the CE vs CE+Brier calibration study.")
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).with_name("runs") / "main")
    parser.add_argument("--register", action="store_true", help="register the spec without running")
    parser.add_argument("--hashes", action="store_true", help="print the harness hashes and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run, resume, or pre-register the study from the command line."""
    args = _parser().parse_args(argv)
    if args.hashes:
        print(f"DATA_SHA256 = {file_sha256(DATA_PATH)!r}")
        print(f"MODEL_SHA256 = {file_sha256(MODEL_PATH)!r}")
        print(f"TRAIN_SHA256 = {file_sha256(TRAIN_PATH)!r}")
        print(f"METRICS_SHA256 = {file_sha256(METRICS_PATH)!r}")
        print(f"CHECKS_SHA256 = {file_sha256(CHECKS_PATH)!r}")
        return 0
    study = build_study()
    if args.register:
        print(f"registered {register_study(study, args.run_dir)}")
        return 0
    result = run_study(study, args.run_dir)
    print(result.summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
