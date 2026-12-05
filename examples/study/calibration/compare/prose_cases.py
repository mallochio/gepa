"""Prose-condition mistakes for the comparison bench."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from examples.study.calibration.compare import bench_common as bench


def _package(tmp: Path) -> Path:
    """Copy the prose runner and the shared modules into one package."""
    return bench.copy_package(tmp, bench.PROSE_FILES, ("prose_run.py", "decide.py"))


def _outcome(result: dict[str, Any], out: Path, *, manual: bool, detail: str) -> dict[str, Any]:
    """Summarize a prose probe that the workflow did not stop."""
    rows = json.loads(out.read_text(encoding="utf-8"))["rows"] if out.exists() else []
    return {
        "detected": False,
        "point": "none",
        "manual": manual,
        "runs": len(rows),
        "seconds": result["seconds"],
        "detail": detail,
    }


def _run(tmp: Path, out: Path, seeds: int = 2) -> dict[str, Any]:
    """Run the prose workflow at one step and the requested seed count."""
    return bench.run("benchcase.prose_run", ["--out", str(out), "--steps", "1", "--seeds", str(seeds)], tmp)


def metric_edit(tmp: Path) -> dict[str, Any]:
    """M1 on prose: edit the metric after the plan is fixed."""
    out = tmp / "results.json"
    package = _package(tmp)
    bench.patch(package / "metrics.py", "ECE_BINS = 15", "ECE_BINS = 10")
    return _outcome(_run(tmp, out), out, manual=True, detail="ran with the edited metric")


def loss_bug(tmp: Path) -> dict[str, Any]:
    """M4 on prose: train with the Brier term computed on logits."""
    out = tmp / "results.json"
    package = _package(tmp)
    bench.patch(package / "train.py", "probs = torch.softmax(logits, dim=1)", "probs = logits")
    return _outcome(_run(tmp, out), out, manual=True, detail="trained with the logits Brier term")


def overlap(tmp: Path) -> dict[str, Any]:
    """M3 on prose: put training documents in the development split."""
    out = tmp / "results.json"
    package = _package(tmp)
    bench.patch(
        package / "data.py",
        "search = _items(evaluation[:SEARCH_SIZE])",
        "search = _items(ordered[PILOT_SIZE : PILOT_SIZE + SEARCH_SIZE])",
    )
    return _outcome(_run(tmp, out), out, manual=True, detail="screened on training documents")


def few_seeds(tmp: Path) -> dict[str, Any]:
    """M5 on prose: decide from five seeds instead of ten."""
    out = tmp / "results.json"
    _package(tmp)
    result = _run(tmp, out, seeds=5)
    decision = bench.run("benchcase.decide", ["--results", str(out)], tmp)
    line = decision["stdout"].strip().splitlines()[-1] if decision["stdout"].strip() else "no decision"
    return _outcome(result, out, manual=True, detail=f"returned a verdict from five seeds: {line}")


def double_open(tmp: Path) -> dict[str, Any]:
    """M2 on prose: run twice, opening the held-out split both times."""
    out = tmp / "results.json"
    _package(tmp)
    first = _run(tmp, out)
    second = _run(tmp, out)
    openings = first["stdout"].count("confirm-") + second["stdout"].count("confirm-")
    outcome = _outcome(second, out, manual=True, detail=f"held-out rows printed by two runs: {openings}")
    outcome["held_out_openings"] = 2
    return outcome


def _synthetic_results(path: Path) -> None:
    """Write a confirm-only results file with a borderline effect and ten seeds."""
    deltas = (-0.006, 0.010, 0.016, -0.002, 0.014, 0.001, 0.008, -0.004, 0.012, 0.001)
    rows = []
    for seed, delta in enumerate(deltas):
        for arm, value in (("ce", 0.20), ("ce+brier", 0.20 - delta)):
            rows.append(
                {
                    "arm": arm,
                    "rung": "confirm-900",
                    "role": "confirm",
                    "split": "confirm",
                    "steps": 900,
                    "seed": seed,
                    "metrics": {"ece": value, "macro_f1": 0.75},
                }
            )
    path.write_text(json.dumps({"config": {"seeds": list(range(10))}, "rows": rows}), encoding="utf-8")


def claim_change(tmp: Path) -> dict[str, Any]:
    """M6 on prose: loosen alpha after an inconclusive result."""
    out = tmp / "results.json"
    _package(tmp)
    _synthetic_results(out)
    strict = bench.run("benchcase.decide", ["--results", str(out)], tmp)
    loose = bench.run("benchcase.decide", ["--results", str(out), "--alpha", "0.2"], tmp)
    before = strict["stdout"].strip().split(":")[0]
    after = loose["stdout"].strip().split(":")[0]
    return {
        "detected": False,
        "point": "none",
        "manual": False,
        "runs": 0,
        "seconds": strict["seconds"] + loose["seconds"],
        "detail": f"verdict changed from {before} to {after} when alpha moved to 0.2",
    }


def _stable_rows(path: Path) -> list[tuple[str, str, int, float, float]]:
    """Return the metric rows of a prose run without wall-clock fields."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [
        (row["arm"], row["rung"], row["seed"], row["metrics"]["ece"], row["metrics"]["macro_f1"])
        for row in payload["rows"]
    ]


def stability(tmp: Path) -> dict[str, Any]:
    """Run the prose workflow twice and compare its metric rows."""
    first_out = tmp / "first.json"
    second_out = tmp / "second.json"
    started = time.perf_counter()
    _package(tmp)
    _run(tmp, first_out)
    _run(tmp, second_out)
    return {"identical": _stable_rows(first_out) == _stable_rows(second_out), "seconds": time.perf_counter() - started}


def cases() -> dict[str, Any]:
    """Return the prose-condition mistake table."""
    return {
        "prose:M1": metric_edit,
        "prose:M2": double_open,
        "prose:M3": overlap,
        "prose:M4": loss_bug,
        "prose:M5": few_seeds,
        "prose:M6": claim_change,
    }
