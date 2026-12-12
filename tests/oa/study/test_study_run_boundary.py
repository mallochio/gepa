"""Whatever an evaluator returns, a study ends with one verdict and a readable ledger; a failed write resumes."""

from __future__ import annotations

import ast
import inspect
import os
import random
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest

from gepa.oa.study import (
    Arm,
    Claim,
    EvaluationResult,
    Guard,
    Ladder,
    Ledger,
    RunContext,
    Rung,
    Split,
    Splits,
    Study,
    StudyResult,
    Verdict,
    run_boundary,
    run_study,
)

HELD_OUT_OPEN = "At rung confirm the held-out data is now open, so this study's one look is used."

CRASHED, STANDS = "crashed", "counted"
CASES: dict[str, tuple[Callable[[EvaluationResult], object], str]] = {
    "string guard in a mapping": (lambda r: {**r.metrics, "quality": "diverged"}, CRASHED),
    "None metric in a mapping": (lambda r: {**r.metrics, "score": None}, CRASHED),
    "NaN guard": (lambda r: _metric(r, float("nan")), CRASHED),
    "infinite metric": (lambda r: EvaluationResult({**r.metrics, "score": float("inf")}, r.info), CRASHED),
    "10**500 guard in a mapping": (lambda r: {**r.metrics, "quality": 10**500}, CRASHED),
    "10**500 guard in an EvaluationResult": (lambda r: _metric(r, 10**500), CRASHED),
    "1e300 guard, finite but too large to analyse": (lambda r: _metric(r, 1e300), CRASHED),
    "guard missing from a mapping": (lambda r: {"score": r.metrics["score"]}, CRASHED),
    "empty mapping": (lambda r: {}, CRASHED),
    "None instead of a result": (lambda r: None, CRASHED),
    "list instead of a result": (lambda r: [r.metrics["score"]], CRASHED),
    "metrics that are a list": (lambda r: EvaluationResult(cast(Any, [0.5]), r.info), CRASHED),
    "evaluator raises": (lambda r: _raise(ValueError("could not read checkpoint")), CRASHED),
    "evaluator raises an exception without text": (lambda r: _raise(_NoTextError()), CRASHED),
    "__float__ raises in a mapping": (lambda r: {**r.metrics, "quality": _BrokenNumber()}, CRASHED),
    "__float__ raises in an EvaluationResult": (lambda r: _metric(r, _BrokenNumber()), CRASHED),
    "metric finite when checked, NaN when stored": (lambda r: _metric(r, _Flip()), CRASHED),
    "NaN item score": (lambda r: _item(r, float("nan")), CRASHED),
    "10**500 item score": (lambda r: _item(r, 10**500), CRASHED),
    "1e300 item score": (lambda r: _item(r, 1e300), CRASHED),
    "NaN, infinity and complex in info": (lambda r: _info(r, log=[float("nan"), float("-inf"), 1 + 2j]), STANDS),
    "dataclass holding a lock in info": (lambda r: _info(r, artifact=_Holder(threading.Lock())), STANDS),
    "5,001-digit integer in info": (lambda r: _info(r, feature_as_integer=10**5000), STANDS),
    "info value whose repr raises": (lambda r: _info(r, value=_NoTextError()), STANDS),
    "info key whose str raises": (lambda r: EvaluationResult(r.metrics, {**r.info, _NoTextError(): 1}), STANDS),
    "info value with a million-character repr": (lambda r: _info(r, value=_HugeRepr()), STANDS),
    "info nested 10,000 deep": (lambda r: _info(r, deep=_nested(10_000)), STANDS),
    "info that contains itself": (lambda r: _info(r, loop=_cycle()), STANDS),
    "info that is not a dict": (lambda r: EvaluationResult(r.metrics, cast(Any, _HugeRepr())), CRASHED),
}


def _scored(candidate: str, context: RunContext) -> EvaluationResult:
    """Score each item of the rung's split; the treatment adds 0.2, and each seed adds its own noise."""
    noise = random.Random(f"{candidate}-{context.seed}-{context.rung.label}")
    lift = 0.2 if candidate == "treatment" else 0.0
    items = context.split.items[: context.rung.examples]
    scores = {f"q{item}": 0.4 + 0.05 * (item % 3) + lift + noise.gauss(0.0, 0.02) for item in items}
    return EvaluationResult(
        metrics={"score": sum(scores.values()) / len(scores), "quality": 1.0}, info={"item_scores": scores}
    )


def _study(evaluator: Callable[..., object] = _scored, name: str = "boundary") -> Study:
    """Return a screen-and-confirm study whose claim counts seeds and items, with one guard."""
    return Study(
        name=name,
        hypothesis="The treatment improves the score.",
        baseline=Arm("baseline", "baseline"),
        treatment=Arm("treatment", "treatment"),
        evaluator=evaluator,
        splits=Splits(Split("dev", tuple(range(8))), Split("held-out", tuple(range(8, 16)))),
        claim=Claim(
            smallest_effect=0.1, expected_seed_sd=0.02, covers="seeds_and_items", guards=(Guard("quality", 0.5),)
        ),
        ladder=Ladder(rungs=(Rung("screen", 1.0, 8, 4, 1.0, "screen"), Rung("confirm", 2.0, 8, 4, 2.0, "confirm"))),
    )


class _BrokenNumber:
    """A metric whose conversion to float raises."""

    def __float__(self) -> float:
        raise RuntimeError("conversion failed")


class _Flip:
    """A metric that converts to a finite float once, and to NaN after that."""

    def __init__(self) -> None:
        self.calls = 0

    def __float__(self) -> float:
        self.calls += 1
        return 0.5 if self.calls == 1 else float("nan")


@dataclass
class _Holder:
    """A dataclass that cannot be copied, because it holds a lock."""

    lock: object


class _NoTextError(Exception):
    """An exception, key, or value whose text cannot be made."""

    def __str__(self) -> str:
        raise RuntimeError("no text")

    __repr__ = __str__
    __hash__ = Exception.__hash__


class _HugeRepr:
    """A value whose repr is a million characters."""

    def __repr__(self) -> str:
        return "x" * 1_000_000


def _raise(error: BaseException) -> object:
    raise error


def _info(result: EvaluationResult, **extra: object) -> EvaluationResult:
    return EvaluationResult(metrics=result.metrics, info={**result.info, **extra})


def _metric(result: EvaluationResult, value: object) -> EvaluationResult:
    metrics: Any = {**result.metrics, "quality": value}
    return EvaluationResult(metrics=metrics, info=result.info)


def _item(result: EvaluationResult, value: object) -> EvaluationResult:
    return _info(result, item_scores={**result.info["item_scores"], "q8": value})


def _nested(depth: int) -> list[object]:
    value: list[object] = []
    for _ in range(depth):
        value = [value]
    return value


def _cycle() -> list[object]:
    value: list[object] = [1.0]
    value.append(value)
    return value


class _BadAtConfirm:
    """Return the scored result, except for the treatment at seed 0 of the confirm rung, which returns make_bad's."""

    def __init__(self, make_bad: Callable[[EvaluationResult], object]) -> None:
        self.make_bad = make_bad

    def __call__(self, candidate: str, context: RunContext) -> object:
        result = _scored(candidate, context)
        if (context.rung.role, context.arm.name, context.seed) != ("confirm", "treatment", 0):
            return result
        return self.make_bad(result)


@pytest.mark.parametrize(("make_bad", "outcome"), CASES.values(), ids=CASES.keys())
def test_every_evaluator_result_ends_with_one_verdict_and_a_readable_ledger(
    tmp_path: Path, make_bad: Callable[[EvaluationResult], object], outcome: str
) -> None:
    clean = run_study(_study(), tmp_path / "clean")
    result = run_study(_study(_BadAtConfirm(make_bad)), tmp_path / "bad")

    ledger = Ledger.open(tmp_path / "bad" / "ledger.jsonl")
    assert len(ledger.events("verdict")) == 1
    assert ledger.sealed_open_count() == 1
    run = ledger.run_records()["treatment|confirm|0"]
    assert run["status"] == outcome
    if outcome == CRASHED:
        assert result.verdict is Verdict.INADMISSIBLE
        assert result.reason.startswith("run crashed: arm treatment at rung confirm, seed 0: ")
        assert result.reason.endswith(HELD_OUT_OPEN)
    else:
        assert (result.verdict, result.reason) == (clean.verdict, clean.reason)
    assert run_study(_study(_BadAtConfirm(make_bad)), tmp_path / "bad") == result


def test_an_unwritable_info_value_is_stored_as_text_up_to_a_cap(tmp_path: Path) -> None:
    def logged(candidate: str, context: RunContext) -> EvaluationResult:
        info = {"lock": _Holder(threading.Lock()), "digits": 10**5000, "bad": _NoTextError(), "huge": _HugeRepr()}
        return _info(_scored(candidate, context), **info)

    run_study(_study(logged), tmp_path)

    info = next(iter(Ledger.open(tmp_path / "ledger.jsonl").run_records().values()))["info"]
    assert info["lock"].startswith("_Holder(lock=<unlocked _thread.lock object at ")
    assert info["digits"] == "<int: repr() raised ValueError>"
    assert info["bad"] == "<_NoTextError: repr() raised RuntimeError>"
    assert info["huge"] == "<_HugeRepr: repr() is over 100,000 characters>"
    assert max(len(line) for line in (tmp_path / "ledger.jsonl").read_text().splitlines()) < 2_000


def _fail_write(patch: pytest.MonkeyPatch, at: int) -> None:
    """Make write ``at`` (counting from 0) to a study ledger fail after its bytes reach the file."""
    store, fsync, writes = Ledger._store, os.fsync, []

    def broken_fsync(fd: int) -> None:
        raise OSError(5, "injected disk error")

    def failing_store(self: Ledger, line: str) -> None:
        writes.extend([line] if self.path.name == "ledger.jsonl" else [])
        if self.path.name != "ledger.jsonl" or len(writes) != at + 1:
            return store(self, line)
        patch.setattr(os, "fsync", broken_fsync)
        try:
            return store(self, line)
        finally:
            patch.setattr(os, "fsync", fsync)

    patch.setattr(Ledger, "_store", failing_store)


@pytest.mark.parametrize("in_campaign", [False, True], ids=["run directory", "campaign"])
def test_a_failed_write_anywhere_in_the_confirm_rung_resumes_to_the_same_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, in_campaign: bool
) -> None:
    """A rerun after a failed write gives the same ledger bytes, and evaluates again only the run it lost."""
    held_out: list[tuple[str, int]] = []

    def counted(candidate: str, context: RunContext) -> EvaluationResult:
        held_out.extend([(context.arm.name, context.seed)] if context.split.name == "held-out" else [])
        return _scored(candidate, context)

    def run(where: Path) -> StudyResult:
        return run_study(_study(counted), None if in_campaign else where, campaign=where if in_campaign else None)

    clean = run(tmp_path / "clean")
    clean_calls, records = list(held_out), Ledger.open(clean.ledger_path).entries
    first = next(index for index, record in enumerate(records) if record["payload"].get("rung") == "confirm")
    for fail_at in range(first, len(records)):
        held_out.clear()
        with monkeypatch.context() as patch, pytest.raises(OSError, match=r"could not be written .* resumes the study"):
            _fail_write(patch, fail_at)
            run(tmp_path / f"fail-{fail_at}")
        resumed = run(tmp_path / f"fail-{fail_at}")
        lost = records[fail_at]["payload"]
        again = [(lost["arm"], lost["seed"])] if records[fail_at]["event"] == "run" else []
        assert (resumed.verdict, resumed.reason) == (clean.verdict, clean.reason), fail_at
        assert resumed.ledger_path.read_bytes() == clean.ledger_path.read_bytes(), fail_at
        assert Ledger.open(resumed.ledger_path).sealed_open_count() == 1
        assert sorted(held_out) == sorted(clean_calls + again), fail_at


def _statements_outside(function: ast.FunctionDef, boundary: ast.Try) -> list[str]:
    return [ast.unparse(statement) for statement in function.body if statement is not boundary]


def test_the_evaluator_call_and_everything_that_reads_its_result_stay_inside_one_try() -> None:
    """Pin the code from the evaluator call to the ledger write, so a new step outside the boundary fails here.

    If this fails, put the new step inside the ``try`` in ``_built_record``, then update the pinned lines.
    """
    module = ast.parse(inspect.getsource(run_boundary))
    functions = {node.name: node for node in module.body if isinstance(node, ast.FunctionDef)}
    built = functions["_built_record"]
    boundary = next(node for node in built.body if isinstance(node, ast.Try))
    calls = [node for node in ast.walk(module) if isinstance(node, ast.Call) and "evaluator" in ast.unparse(node.func)]

    assert [handler.type and ast.unparse(handler.type) for handler in boundary.handlers] == ["Exception"]
    assert calls and all(any(call is node for node in ast.walk(boundary)) for call in calls)
    assert _statements_outside(built, boundary)[1:] == [
        "where = f'arm {context.arm.name} at rung {context.rung.label}, seed {context.seed}'",
        "step = 'the evaluator raised'",
        "opened = HELD_OUT_OPEN if context.rung.role == 'confirm' else ''",
        "return ledger.prepare('run', _payload(key, context, 'crashed', reason=f\"{where}: {problem.rstrip('.')}.{opened}\"))",
    ]
    assert [ast.unparse(statement) for statement in functions["run_one"].body[-4:]] == [
        "context = RunContext(rung=rung, arm=arm, seed=seed, split=study.splits.for_role(rung.role))",
        "payload = ledger.write(*_built_record(study, ledger, key, context, runs))['payload']",
        "runs[key] = payload",
        "return crash_verdict(study, ledger, payload) if payload['status'] == 'crashed' else None",
    ]
