"""Plant six mistakes in the prose and Gauntlet workflows and record detection."""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from examples.study.calibration.compare import bench_common as bench
from examples.study.calibration.compare import prose_cases
from gepa.oa.study import (
    Arm,
    Claim,
    Guard,
    Ladder,
    Rung,
    SpecChangedError,
    Split,
    Splits,
    Study,
    SyntheticArmEvaluator,
    Verdict,
    open_confirm_split,
    run_study,
)
from gepa.oa.study.gates import EffectType
from gepa.oa.study.simulation import effect_for_sd_ratio


def _classify(result: dict[str, Any], runs: int) -> dict[str, Any]:
    """Classify where a Gauntlet case stopped."""
    text = result["stdout"] + result["stderr"]
    if "preflight" in text:
        point = "preflight"
    elif "spec hash changed" in text:
        point = "registration"
    elif "confirm split opened" in text:
        point = "run"
    elif "cannot be confirmed" in text or "Raise seeds" in text:
        point = "construction"
    elif "INADMISSIBLE" in text:
        point = "verdict"
    else:
        point = "none"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    why = next((line for line in lines if line.startswith("Why:")), lines[-1] if lines else "")
    return {"detected": point != "none", "point": point, "runs": runs, "seconds": result["seconds"], "detail": why}


def _gauntlet(package: Path, run_dir: Path) -> dict[str, Any]:
    """Run a copied Gauntlet study and classify its stop."""
    result = bench.run("benchcase.study", ["--run-dir", str(run_dir)], package.parent)
    return _classify(result, bench.ledger_runs(run_dir))


def metric_edit(tmp: Path) -> dict[str, Any]:
    """M1: edit the ECE metric after registration."""
    package = bench.copy_package(tmp, bench.GAUNTLET_FILES)
    run_dir = tmp / "runs"
    bench.run("benchcase.study", ["--register", "--run-dir", str(run_dir)], tmp)
    bench.patch(package / "metrics.py", "ECE_BINS = 15", "ECE_BINS = 10")
    return _gauntlet(package, run_dir)


def loss_bug(tmp: Path) -> dict[str, Any]:
    """M4: compute the training Brier term on logits, before registration."""
    package = bench.copy_package(tmp, bench.GAUNTLET_FILES)
    bench.patch(package / "train.py", "probs = torch.softmax(logits, dim=1)", "probs = logits")
    bench.update_hash(package / "study.py", "train.py", bench.sha256(package / "train.py"))
    return _gauntlet(package, tmp / "runs")


def overlap(tmp: Path) -> dict[str, Any]:
    """M3: put training documents in the development split, before registration."""
    package = bench.copy_package(tmp, bench.GAUNTLET_FILES)
    bench.patch(
        package / "data.py",
        "search = _items(evaluation[:SEARCH_SIZE])",
        "search = _items(ordered[PILOT_SIZE : PILOT_SIZE + SEARCH_SIZE])",
    )
    bench.update_hash(package / "study.py", "data.py", bench.sha256(package / "data.py"))
    return _gauntlet(package, tmp / "runs")


def few_seeds(tmp: Path) -> dict[str, Any]:
    """M5: register five seeds instead of ten."""
    package = bench.copy_package(tmp, bench.GAUNTLET_FILES)
    bench.patch(package / "study.py", "720, 10,", "720, 5,")
    return _gauntlet(package, tmp / "runs")


def _small_study() -> Study:
    """Return a fast synthetic study for mechanism-level mistakes."""
    effect = effect_for_sd_ratio(0.25, EffectType.CONSTANT, magnitude=0.2)
    return Study(
        name="mechanism",
        hypothesis="The treatment improves the score.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=SyntheticArmEvaluator(effect),
        splits=Splits(Split("dev", tuple(range(20))), Split("held-out", tuple(range(20, 40)))),
        claim=Claim(metric="score", smallest_effect=0.1, expected_seed_sd=0.02, guards=(Guard("quality", 0.01),)),
        ladder=Ladder(
            rungs=(Rung("screen", 1.0, 8, 4, 1.0, "screen"), Rung("confirm", 2.0, 8, 4, 2.0, "confirm")),
            budget=3.0,
        ),
    )


def double_open(tmp: Path) -> dict[str, Any]:
    """M2: open the held-out split twice under one registration."""
    study = _small_study()
    started = time.perf_counter()
    assert open_confirm_split(study, tmp) is None
    second = open_confirm_split(study, tmp)
    detected = second is not None and second.verdict is Verdict.INADMISSIBLE
    return {
        "detected": detected,
        "point": "run" if detected else "none",
        "runs": 0,
        "seconds": time.perf_counter() - started,
        "detail": "" if second is None else second.reason,
    }


def claim_change(tmp: Path) -> dict[str, Any]:
    """M6: loosen alpha after the study has recorded a verdict."""
    study = _small_study()
    started = time.perf_counter()
    first = run_study(study, tmp / "run")
    changed = replace(study, claim=replace(study.claim, alpha=0.2))
    try:
        second = run_study(changed, tmp / "run")
        refusal = ""
        outcome = f"changed {second.verdict.value}: {second.reason}"
    except SpecChangedError as exc:
        refusal = str(exc)
        outcome = f"changed refused: {refusal}"
    return {
        "detected": bool(refusal),
        "point": "registration" if refusal else "none",
        "runs": 0,
        "seconds": time.perf_counter() - started,
        "detail": f"first {first.verdict.value}, {outcome}",
    }


def gauntlet_stability(run_dir: Path) -> dict[str, Any]:
    """Rerun the main study's ledger and check that no new runs are charged."""
    if not (run_dir / "ledger.jsonl").exists():
        return {"identical": False, "new_runs": -1, "detail": "main run not found"}
    before = bench.ledger_runs(run_dir)
    result = bench.run("examples.study.calibration.study", ["--run-dir", str(run_dir)], bench.ROOT)
    after = bench.ledger_runs(run_dir)
    verdict = next((line for line in result["stdout"].splitlines() if line.startswith("Verdict:")), "")
    return {"identical": after == before, "new_runs": after - before, "detail": verdict}


def cases() -> dict[str, Any]:
    """Return the Gauntlet-condition mistake table."""
    return {
        "gauntlet:M1": metric_edit,
        "gauntlet:M2": double_open,
        "gauntlet:M3": overlap,
        "gauntlet:M4": loss_bug,
        "gauntlet:M5": few_seeds,
        "gauntlet:M6": claim_change,
    }


def _run_all(tmp: Path) -> dict[str, Any]:
    """Run every planted mistake in both conditions and both stability checks."""
    outcomes = {}
    table = {**cases(), **prose_cases.cases()}
    for name, function in table.items():
        case_dir = tmp / name.replace(":", "_")
        case_dir.mkdir()
        outcomes[name] = function(case_dir)
    outcomes["prose:stability"] = prose_cases.stability(tmp / "prose_stability")
    outcomes["gauntlet:stability"] = gauntlet_stability(bench.CALIBRATION / "runs" / "main")
    return outcomes


def main() -> int:
    """Run the comparison, print a table, and write the JSON evidence."""
    output = bench.CALIBRATION / "runs" / "compare.json"
    with tempfile.TemporaryDirectory() as directory:
        outcomes = _run_all(Path(directory))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(outcomes, indent=2), encoding="utf-8")
    for name, outcome in outcomes.items():
        if "detected" in outcome:
            print(
                f"{name:18} detected={str(outcome['detected']):5} point={outcome['point']:12} "
                f"runs={outcome.get('runs', 0):2} seconds={outcome.get('seconds', 0):5.1f}  {outcome.get('detail', '')}"
            )
        else:
            print(f"{name:18} {outcome}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
