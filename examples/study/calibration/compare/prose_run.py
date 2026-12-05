"""Run the prose-plan experiment: train both arms at every rung and seed."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from examples.study.calibration.data import Dataset, Item, get_data
from examples.study.calibration.metrics import evaluate
from examples.study.calibration.train import predict, train_model

SEEDS = tuple(range(1000, 1010))
ARMS: dict[str, dict[str, Any]] = {
    "ce": {"ce_weight": 1.0, "brier_weight": 0.0, "label_smoothing": 0.0},
    "ce+brier": {"ce_weight": 1.0, "brier_weight": 0.75, "label_smoothing": 0.0},
}
DEFAULT_STEPS = (300, 600, 900)
EXAMPLES = 720


def rungs(step_text: str) -> tuple[tuple[str, int, str, str], ...]:
    """Return the four-field rung table from a comma-separated step list."""
    values = [int(value) for value in step_text.split(",")]
    if not values:
        raise ValueError("at least one step is required")
    while len(values) < 3:
        values.append(values[-1])
    steps = tuple(values[:3])
    roles = ("screen", "scale", "confirm")
    labels = ("screen", "scale", "confirm")
    return tuple(
        (f"{label}-{step}", step, "confirm" if role == "confirm" else "dev", role)
        for label, step, role in zip(labels, steps, roles, strict=True)
    )


def _items(data: Dataset, split: str) -> tuple[Item, ...]:
    """Return the first 720 documents of the named split."""
    source = data.confirm if split == "confirm" else data.search
    return tuple(source)[:EXAMPLES]


def run_one(
    arm: str, recipe: dict[str, Any], rung: tuple[str, int, str, str], seed: int, data: Dataset
) -> dict[str, Any]:
    """Train one arm at one rung and seed, and score its split."""
    label, steps, split_name, role = rung
    started = time.perf_counter()
    model, _ = train_model(recipe, data, steps, seed)
    items = _items(data, split_name)
    probabilities = predict(model, items, data.stoi, data.fit_ids.size(1))
    labels = torch.tensor([item.label for item in items], dtype=torch.long)
    metrics = evaluate(probabilities, labels)
    return {
        "arm": arm,
        "rung": label,
        "role": role,
        "split": split_name,
        "steps": steps,
        "seed": seed,
        "metrics": metrics,
        "wall_seconds": time.perf_counter() - started,
    }


def main(argv: list[str] | None = None) -> int:
    """Run every arm, rung, and seed and write a JSON results file."""
    parser = argparse.ArgumentParser(description="Run the prose-plan calibration experiment.")
    parser.add_argument("--out", type=Path, default=Path("runs/prose/results.json"))
    parser.add_argument("--steps", default=",".join(str(step) for step in DEFAULT_STEPS))
    parser.add_argument("--seeds", type=int, default=len(SEEDS))
    args = parser.parse_args(argv)
    data = get_data()
    table = rungs(args.steps)
    rows = []
    for rung in table:
        for seed in SEEDS[: args.seeds]:
            for arm, recipe in ARMS.items():
                row = run_one(arm, recipe, rung, seed, data)
                rows.append(row)
                print(f"{rung[0]} {arm} seed {seed} ece {row['metrics']['ece']:.4f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    config = {"seeds": list(SEEDS[: args.seeds]), "steps": [rung[1] for rung in table], "examples": EXAMPLES}
    args.out.write_text(json.dumps({"config": config, "rows": rows}, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
