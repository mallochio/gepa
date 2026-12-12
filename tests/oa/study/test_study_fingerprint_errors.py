"""A spec whose fingerprint raises can no longer be hashed: refused on resume, INADMISSIBLE in a run."""

from __future__ import annotations

from pathlib import Path

import pytest

from gepa.oa.study import (
    Arm,
    CheckResult,
    Claim,
    Ledger,
    SpecChangedError,
    Split,
    Splits,
    Study,
    Verdict,
    check,
    confirm,
    ladder,
    run_study,
    screen,
)


class _Fixture:
    """A value a check names, whose fingerprint fails once its limit is cleared."""

    def __init__(self) -> None:
        self.limit: int | None = 1

    def spec_fingerprint(self) -> dict[str, int]:
        return {"limit": int(self.limit)}


def _study(evaluator, checks) -> Study:
    return Study(
        name="fingerprint",
        hypothesis="The treatment raises the score.",
        baseline=Arm("baseline", 0.0),
        treatment=Arm("treatment", 0.2),
        evaluator=evaluator,
        splits=Splits(dev=Split("dev", tuple(range(8))), held_out=Split("held-out", tuple(range(8, 16)))),
        claim=Claim(metric="score", smallest_effect=0.1, expected_seed_sd=0.02),
        ladder=ladder(screen(1), confirm(2), seeds=4, items=8),
        checks=checks,
    )


def test_a_fingerprint_that_fails_during_a_run_is_inadmissible_before_the_split_opens(tmp_path: Path) -> None:
    fixture = _Fixture()

    @check("my: fixture is set")
    def fixture_set(settings):
        return CheckResult(fixture is not None, "")

    def evaluate(candidate, context):
        if context.rung.role == "screen" and candidate > 0:
            fixture.limit = None
        return {"score": candidate}

    result = run_study(_study(evaluate, (fixture_set,)), tmp_path)

    assert result.verdict is Verdict.INADMISSIBLE
    assert result.reason.startswith("spec can no longer be hashed: a fingerprint raised TypeError")
    assert Ledger.open(tmp_path / "ledger.jsonl").sealed_open_count() == 0


def test_a_fingerprint_that_fails_before_resume_is_refused_and_writes_nothing(tmp_path: Path) -> None:
    fixture = _Fixture()

    @check("my: fixture is set")
    def fixture_set(settings):
        return CheckResult(fixture is not None, "")

    interrupted = []

    def evaluate(candidate, context):
        if not interrupted:
            interrupted.append(context.rung.label)
            fixture.limit = None
            raise KeyboardInterrupt
        return {"score": candidate}

    study = _study(evaluate, (fixture_set,))
    with pytest.raises(KeyboardInterrupt):
        run_study(study, tmp_path)
    before = (tmp_path / "ledger.jsonl").read_bytes()

    with pytest.raises(SpecChangedError, match="can no longer be hashed"):
        run_study(study, tmp_path)
    assert (tmp_path / "ledger.jsonl").read_bytes() == before
