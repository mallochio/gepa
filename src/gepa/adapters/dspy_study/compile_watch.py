"""Record the item errors a DSPy optimizer swallows while it compiles, so a study can fail closed or count them."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from dspy.utils.callback import BaseCallback

from gepa.oa.study import StudyResult
from gepa.oa.study.ledger import Ledger


class CompileWatch(BaseCallback):
    """Count the errors DSPy's optimizers log and skip during one compile.

    A metric error, or a program error on a call that is not a compile item, fails the compile. A program error on
    a training or validation item is counted, and the compile goes on as the optimizer intended.
    """

    def __init__(self, program_class: type, items: Mapping[str, Sequence[Any]]) -> None:
        """Watch the calls to ``program_class``, and name each error by its position in ``items``."""
        self.program_class = program_class
        self.items = items
        self.errors: list[str] = []
        self.failed: dict[str, set[int]] = {label: set() for label in items}
        self.first_program_error: str | None = None
        self._calls: dict[str, Any] = {}
        self._lock = threading.Lock()

    def metric(self, metric: Callable[..., float]) -> Callable[..., float]:
        """Return ``metric`` with the same results, recording each item it raises on before the error propagates."""

        def watched(gold: Any, pred: Any, *args: Any, **kwargs: Any) -> float:
            """Score one prediction, recording the item if the metric raises."""
            try:
                return metric(gold, pred, *args, **kwargs)
            except Exception as exc:
                self._fail(gold.inputs().toDict(), exc)
                raise

        return watched

    def on_module_start(self, call_id: str, instance: Any, inputs: dict[str, Any]) -> None:
        """Remember the inputs of each call to the program."""
        if type(instance) is self.program_class:
            self._calls[call_id] = inputs

    def on_module_end(self, call_id: str, outputs: Any, exception: BaseException | None = None) -> None:
        """Record a call to the program that raised."""
        inputs = self._calls.pop(call_id, None)
        if inputs is not None and exception is not None:
            self._program_error(inputs.get("kwargs", inputs), exception)

    def raise_if_failed(self, arm: str, stopped_by: BaseException | None = None) -> None:
        """Fail the compile, naming the first error and how many there were.

        Pass ``stopped_by`` when DSPy raised: it stops an optimizer once its errors reach ``max_errors``, so the
        error names the item that was counted before the stop.
        """
        if self.errors:
            raise RuntimeError(
                f"compile of arm {arm!r} failed on {len(self.errors)} item(s); first: {self.errors[0]}"
            ) from stopped_by
        if stopped_by is not None and self.first_program_error is not None:
            raise RuntimeError(
                f"compile of arm {arm!r} stopped by {type(stopped_by).__name__}: {stopped_by}; "
                f"first: {self.first_program_error}"
            ) from stopped_by

    def program_report(self) -> dict[str, Any] | None:
        """Return how many items the program failed on in each split and the first error, or None if it failed on none."""
        if self.first_program_error is None:
            return None
        counts = {
            label: {"failed": len(self.failed[label]), "attempted": len(examples)}
            for label, examples in self.items.items()
        }
        return {**counts, "first": self.first_program_error}

    def _program_error(self, inputs: Mapping[str, Any], exc: BaseException) -> None:
        """Count a program error on a compile item; any other program error fails the compile."""
        where = self._locate(inputs)
        if where is None:
            self._fail(inputs, exc)
            return
        label, index = where
        with self._lock:
            self.failed[label].add(index)
            if self.first_program_error is None:
                self.first_program_error = f"{label} item {index} raised {type(exc).__name__}: {exc}"

    def _fail(self, inputs: Mapping[str, Any], exc: BaseException) -> None:
        """Record one error that fails the compile, naming the item by its position in the first split that holds it."""
        where = self._locate(inputs)
        name = f"{where[0]} item {where[1]}" if where else "a compile call"
        with self._lock:
            self.errors.append(f"{name} raised {type(exc).__name__}: {exc}")

    def _locate(self, inputs: Mapping[str, Any]) -> tuple[str, int] | None:
        """Return the split and position of the item with these inputs, if it is a compile item."""
        for label, examples in self.items.items():
            for index, example in enumerate(examples):
                if example.inputs().toDict() == inputs:
                    return label, index
        return None


def with_compile_lines(result: StudyResult, study: Any) -> StudyResult:
    """Add one line per compiled arm: the training items its program failed on, out of those its runs compiled on.

    Each run compiles on ``min(scale, train size)`` training items, so the count is the same for every seed. A line
    is added only when some program failed, so a clean study's summary does not change.
    """
    sizes = {rung.label: min(int(rung.scale), len(study.train)) for rung in study.core.ladder.rungs}
    counts = {
        arm.name: {"failed": 0, "attempted": 0, "runs": 0}
        for arm in (study.baseline, study.treatment)
        if not arm.uncompiled
    }
    firsts: dict[str, str] = {}
    for payload in Ledger.open(result.ledger_path).run_records().values():
        if payload.get("status") != "counted" or payload.get("arm") not in counts:
            continue
        count = counts[payload["arm"]]
        count["attempted"] += sizes[payload["rung"]]
        count["runs"] += 1
        errors = payload.get("info", {}).get("compile_program_errors")
        if errors:
            count["failed"] += errors["train"]["failed"]
            firsts.setdefault(payload["arm"], errors["first"])
    if not firsts:
        return result
    lines = [
        f"compile of arm {name!r}: program failed on {c['failed']} of {c['attempted']} training items across "
        f"{c['runs']} runs" + (f"; first: {firsts[name]}" if name in firsts else "")
        for name, c in counts.items()
    ]
    return replace(result, summary="\n".join([result.summary, *lines]))
