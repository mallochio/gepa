"""The smallest useful Study, with a stand-in evaluator.

Run ``uv run python -m examples.study.quickstart`` to see ``study.check()``, or add ``--run`` to run
the study into ``runs/tiny-lift`` and print its summary. Replace ``score`` with your own training and
evaluation function, then call ``run_study(build_study(), "runs/tiny-lift")``.
"""

from __future__ import annotations

import argparse
import math
import random
import statistics

from gepa.oa.study import Arm, Claim, RunContext, Split, Splits, Study, run_study


def build_study() -> Study:
    """Return the quickstart Study."""

    def score(candidate: dict[str, float], context: RunContext) -> dict[str, float]:
        """Return one noisy score for one arm, seed, and rung, from the items of the split it is handed."""
        generator = random.Random(f"{context.seed}-{context.arm.name}")
        compute = 0.01 * math.log2(context.rung.scale)
        items = context.split.items[: context.rung.examples]
        difficulty = 0.01 * statistics.fmean(item % 7 for item in items)
        return {"score": 0.60 - difficulty + candidate["lift"] + compute + generator.gauss(0.0, 0.02)}

    return Study(
        name="tiny-lift",
        hypothesis="A lift of 0.08 raises the score.",
        baseline=Arm("baseline", {"lift": 0.0}),
        treatment=Arm("treatment", {"lift": 0.08}),
        evaluator=score,
        splits=Splits(
            dev=Split("dev", tuple(range(120))),
            held_out=Split("held-out", tuple(range(120, 240))),
        ),
        claim=Claim(metric="score", smallest_effect=0.05, expected_seed_sd=0.04),
    )


def main(argv: list[str] | None = None) -> None:
    """Print the dry run, or run the study into ``runs/tiny-lift`` and print its summary."""
    parser = argparse.ArgumentParser(description="Check the quickstart Study, or run it.")
    parser.add_argument("--run", action="store_true", help="run the study into runs/tiny-lift")
    args = parser.parse_args(argv)
    study = build_study()
    if args.run:
        print(run_study(study, "runs/tiny-lift").summary)
    else:
        print(study.check())


if __name__ == "__main__":
    main()
