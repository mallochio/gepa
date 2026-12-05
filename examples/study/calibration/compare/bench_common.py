"""Shared file, process, and ledger helpers for the comparison bench."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
CALIBRATION = ROOT / "examples" / "study" / "calibration"
COMPARE = CALIBRATION / "compare"
PACKAGE = "examples.study.calibration"
GAUNTLET_FILES = ("__init__.py", "checks.py", "data.py", "metrics.py", "model.py", "train.py", "study.py")
PROSE_FILES = ("__init__.py", "data.py", "metrics.py", "model.py", "train.py")
HASH_NAMES = {
    "data.py": "DATA_SHA256",
    "model.py": "MODEL_SHA256",
    "train.py": "TRAIN_SHA256",
    "metrics.py": "METRICS_SHA256",
    "checks.py": "CHECKS_SHA256",
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_package(destination: Path, files: tuple[str, ...], extra: tuple[str, ...] = ()) -> Path:
    """Copy modules with rewritten imports and refresh their hash constants."""
    package = destination / "benchcase"
    package.mkdir(parents=True)
    for name in files:
        text = (CALIBRATION / name).read_text(encoding="utf-8").replace(PACKAGE, "benchcase")
        (package / name).write_text(text, encoding="utf-8")
    for name in extra:
        text = (COMPARE / name).read_text(encoding="utf-8").replace(PACKAGE, "benchcase")
        (package / name).write_text(text, encoding="utf-8")
    if "study.py" in files:
        for filename in HASH_NAMES:
            update_hash(package / "study.py", filename, sha256(package / filename))
    return package


def patch(path: Path, old: str, new: str) -> None:
    """Replace every exact occurrence of a string in a file."""
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise ValueError(f"mutation target not found in {path.name}: {old!r}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def update_hash(study_path: Path, filename: str, value: str) -> None:
    """Rewrite a harness hash constant in a copied study module."""
    constant = HASH_NAMES[filename]
    text = study_path.read_text(encoding="utf-8")
    study_path.write_text(re.sub(rf'{constant} = "[0-9a-f]+"', f'{constant} = "{value}"', text), encoding="utf-8")


def run(module: str, args: list[str], cwd: Path) -> dict[str, Any]:
    """Run a module in a copy and capture its output and wall time."""
    started = time.perf_counter()
    environment = {**os.environ, "PYTHONPATH": str(cwd)}
    process = subprocess.run(
        [sys.executable, "-m", module, *args], cwd=cwd, env=environment, capture_output=True, text=True
    )
    return {
        "returncode": process.returncode,
        "stdout": process.stdout,
        "stderr": process.stderr,
        "seconds": time.perf_counter() - started,
    }


def ledger_runs(run_dir: Path) -> int:
    """Count run records in a ledger, or zero when no ledger exists."""
    path = run_dir / "ledger.jsonl"
    if not path.exists():
        return 0
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sum(record.get("event") == "run" for record in events)
