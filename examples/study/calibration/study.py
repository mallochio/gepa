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
TRAIN_PATH = Path(__file__).with_name("train.py")
CHECKS_PATH = Path(__file__).with_name("checks.py")
DATA_SHA256 = "45120084b2c76ae93e4706937149729be07d8816db5cb33dc1f8f482c059a45b"
TRAIN_SHA256 = "b4db383c34f981bb273a23cd83a272d23587cc2f344f3f52f267a41294201911"
CHECKS_SHA256 = "76a7cc26d55b88104ee14aad0d1c7e41c0460a9b1fb7b2c32b53d6a5573dc3f0"


def _claim() -> Claim:
    """Return the frozen claim and its guard."""
    return Claim(
        metric="ece",
        direction="lower",
        smallest_effect=0.015,
        expected_seed_sd=0.01,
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
        budget=60.0,
    )


def _preflight(dataset: Dataset) -> tuple[Any, ...]:
    """Return the harness checks and the calibration preflight pack."""
    return (
        evaluation_harness_unchanged(DATA_PATH, DATA_SHA256),
        evaluation_harness_unchanged(TRAIN_PATH, TRAIN_SHA256),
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
        print(f"TRAIN_SHA256 = {file_sha256(TRAIN_PATH)!r}")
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
