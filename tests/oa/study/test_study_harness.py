"""The harness, the always-on core checks, and checks written as plain functions."""

from __future__ import annotations

import importlib
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest

from gepa.oa.study import (
    Arm,
    CheckResult,
    Claim,
    PreflightCheck,
    Search,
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
from gepa.oa.study.harness import harness_modules
from gepa.oa.study.preflight import always_pass

EVALUATOR = """
import random

from {package}.helper import lift


def evaluate(candidate, context):
    noise = random.Random(f"{{context.seed}}-{{context.arm.name}}").gauss(0.0, 0.01)
    return {{"score": 0.5 + lift(candidate) + noise}}
"""


def _evaluator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    package = f"harness_{tmp_path.name}"
    (tmp_path / package).mkdir()
    (tmp_path / package / "__init__.py").write_text("")
    (tmp_path / package / "helper.py").write_text("def lift(candidate):\n    return candidate\n")
    (tmp_path / package / "study_code.py").write_text(EVALUATOR.format(package=package))
    monkeypatch.syspath_prepend(str(tmp_path))
    return importlib.import_module(f"{package}.study_code").evaluate, tmp_path / package / "helper.py"


def _study(evaluator, **fields) -> Study:
    return Study(
        name="harness",
        hypothesis="The treatment raises the score.",
        baseline=Arm("baseline", 0.0),
        treatment=Arm("treatment", 0.2),
        evaluator=evaluator,
        splits=Splits(dev=Split("dev", tuple(range(8))), held_out=Split("held-out", tuple(range(8, 16)))),
        claim=Claim(metric="score", smallest_effect=0.1, expected_seed_sd=0.02),
        ladder=ladder(screen(1), confirm(2), seeds=4, items=8),
        **fields,
    )


def test_an_imported_helper_nobody_listed_is_hashed_and_an_edit_is_caught(tmp_path: Path, monkeypatch) -> None:
    evaluator, helper = _evaluator(tmp_path, monkeypatch)
    study = _study(evaluator, checks=())
    helper.write_text("def lift(candidate):\n    return 2 * candidate\n")

    result = run_study(study, tmp_path / "run")

    assert result.verdict is Verdict.INADMISSIBLE
    assert f"core: harness_{tmp_path.name}.helper unchanged failed" in result.reason


def test_a_listed_data_file_is_pinned_and_an_edit_is_caught(tmp_path: Path, monkeypatch) -> None:
    evaluator, _ = _evaluator(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    data = Path("items.csv")
    data.write_text("id\n1\n")
    study = _study(evaluator, harness=[data])
    data.write_text("id\n2\n")

    result = run_study(study, tmp_path / "run")

    assert result.verdict is Verdict.INADMISSIBLE
    assert "core: items.csv unchanged failed" in result.reason
    with pytest.raises(ValueError, match="is absolute"):
        _study(evaluator, harness=[tmp_path / "items.csv"])


def test_a_listed_file_named_like_an_imported_module_is_refused(tmp_path: Path, monkeypatch) -> None:
    evaluator, _ = _evaluator(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    Path(f"harness_{tmp_path.name}.helper").write_text("config=1\n")

    with pytest.raises(ValueError, match="same name as the imported module"):
        _study(evaluator, harness=[f"harness_{tmp_path.name}.helper"])


def test_a_file_edited_between_runs_is_caught_on_resume_before_any_training(tmp_path: Path, monkeypatch) -> None:
    inner, _ = _evaluator(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    data = Path("items.csv")
    data.write_text("id\n1\n")
    calls: list[str] = []

    def evaluate(candidate, context):
        calls.append(context.rung.label)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return inner(candidate, context)

    study = _study(evaluate, harness=[data])
    with pytest.raises(KeyboardInterrupt):
        run_study(study, tmp_path / "run")
    data.write_text("id\n2\n")

    result = run_study(study, tmp_path / "run")

    assert result.verdict is Verdict.INADMISSIBLE
    assert "core: items.csv unchanged failed" in result.reason
    assert calls == ["screen"]


def test_a_script_run_by_path_is_named_like_its_module(tmp_path: Path) -> None:
    package = tmp_path / "scripts_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "run.py").write_text("")
    script = ModuleType("__main__")
    script.__file__ = str(package / "run.py")
    script.__spec__ = None

    assert list(harness_modules([script])) == ["scripts_pkg.run"]


def test_the_dry_run_runs_the_preflights_and_skips_the_pilot_when_one_fails(tmp_path: Path, monkeypatch) -> None:
    evaluator, _ = _evaluator(tmp_path, monkeypatch)

    @check("my: fails")
    def fails():
        return CheckResult(False, "intentional failure")

    report = _study(evaluator, checks=(fails,)).check()
    passing = str(_study(evaluator, checks=()).check())

    assert "    FAILED my: fails (baseline on screen): intentional failure" in str(report)
    assert report.metrics == {}
    assert "  preflight    3 checks passed for each arm at every rung; checks may call the evaluator" in passing


def test_the_core_checks_run_beside_the_authors_own(tmp_path: Path, monkeypatch) -> None:
    evaluator, _ = _evaluator(tmp_path, monkeypatch)
    names = [check.name for check in _study(evaluator, checks=(always_pass("my: check"),)).preflight]

    assert names == [
        "core: splits disjoint",
        f"core: harness_{tmp_path.name}.helper unchanged",
        f"core: harness_{tmp_path.name}.study_code unchanged",
        "my: check",
    ]
    assert run_study(_study(evaluator, checks=()), tmp_path / "run").verdict is Verdict.CONFIRMED


def test_checks_and_preflight_together_are_refused_and_replace_rebuilds_the_checks(tmp_path: Path, monkeypatch) -> None:
    evaluator, _ = _evaluator(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="not both"):
        _study(evaluator, checks=(), preflight=(PreflightCheck("old", always_pass().check),))

    study = _study(evaluator, checks=(always_pass("my: check"),))
    changed = replace(study, checks=())

    assert [check.name for check in changed.preflight][-1] != "my: check"
    assert replace(study, why="").spec_hash() == study.spec_hash()


@check("my: settings are positive")
def _settings_positive(settings):
    return CheckResult(settings >= 0, f"settings {settings}")


@check("my: settings are positive")
def _settings_positive_edited(settings):
    return CheckResult(settings >= -1, f"settings {settings}")


@check("my: run sees its split")
def _run_sees_split(settings, run):
    del settings
    return CheckResult(len(run.split.items) == 8, f"{len(run.split.items)} items")


def test_a_plain_check_runs_with_the_arguments_it_takes(tmp_path: Path, monkeypatch) -> None:
    evaluator, _ = _evaluator(tmp_path, monkeypatch)
    study = _study(evaluator, checks=(_settings_positive, _run_sees_split))
    failing = replace(study, baseline=Arm("baseline", -0.5))

    assert run_study(study, tmp_path / "run").verdict is Verdict.CONFIRMED
    result = run_study(failing, tmp_path / "failing")
    assert result.verdict is Verdict.INADMISSIBLE
    assert "my: settings are positive failed: settings -0.5" in result.reason


def test_an_edit_to_a_checks_body_changes_the_spec_hash(tmp_path: Path, monkeypatch) -> None:
    evaluator, _ = _evaluator(tmp_path, monkeypatch)
    first = _study(evaluator, checks=(_settings_positive, _run_sees_split))
    edited = _study(evaluator, checks=(_settings_positive_edited, _run_sees_split))

    assert first.spec_hash() != edited.spec_hash()
    payloads = [study.spec_payload()["preflight"] for study in (first, edited)]
    assert payloads[0][-1] == payloads[1][-1]
    with pytest.raises(TypeError, match=r"\(settings, run\)"):

        @check("my: too many")
        def too_many(settings, run, extra):
            return CheckResult(True, "")


def test_installed_packages_are_left_out_wherever_they_live(tmp_path: Path, monkeypatch) -> None:
    evaluator, _ = _evaluator(tmp_path, monkeypatch)
    vendored = tmp_path / "venv" / "lib" / "site-packages" / f"vendored_{tmp_path.name}.py"
    vendored.parent.mkdir(parents=True)
    vendored.write_text("def helper():\n    return 0\n")
    monkeypatch.syspath_prepend(str(vendored.parent))
    module = importlib.import_module(vendored.stem)

    names = [check.name for check in _study(evaluator, checks=(), harness=()).preflight]
    with_vendored = harness_modules([evaluator, module.helper])

    assert vendored.stem not in with_vendored
    assert len(names) == 3


def _threshold(limit, reference=None):
    @check("my: threshold")
    def threshold():
        return CheckResult(limit > 0 and reference is None, f"limit {limit}")

    return threshold


def test_a_plain_value_a_check_closes_over_changes_the_spec_hash(tmp_path: Path, monkeypatch) -> None:
    evaluator, _ = _evaluator(tmp_path, monkeypatch)
    positive = _study(evaluator, checks=(_threshold(1),))

    assert positive.spec_hash() != _study(evaluator, checks=(_threshold(-1),)).spec_hash()
    assert positive.spec_hash() == _study(evaluator, checks=(_threshold(1),)).spec_hash()
    with pytest.raises(ValueError, match="captured 'reference' is of type object"):
        _study(evaluator, checks=(_threshold(1, object()),))


def test_a_retargeted_symlink_in_the_harness_is_caught_on_resume(tmp_path: Path, monkeypatch) -> None:
    inner, _ = _evaluator(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    Path("a.txt").write_text("0\n")
    Path("b.txt").write_text("1\n")
    Path("data.txt").symlink_to("a.txt")
    calls: list[str] = []

    def evaluate(candidate, context):
        calls.append(Path("data.txt").read_text())
        if len(calls) == 2:
            raise KeyboardInterrupt
        return inner(candidate, context)

    study = _study(evaluate, harness=["data.txt"])
    with pytest.raises(KeyboardInterrupt):
        run_study(study, tmp_path / "run")
    Path("link").symlink_to("b.txt")
    Path("link").replace("data.txt")

    assert run_study(study, tmp_path / "run").verdict is Verdict.INADMISSIBLE
    assert len(calls) == 2


def test_a_resume_during_confirm_preflights_writes_the_same_ledger(tmp_path: Path, monkeypatch) -> None:
    evaluator, _ = _evaluator(tmp_path, monkeypatch)
    pause = [False]

    def before_open(candidate, context):
        if pause[0] and candidate > 0 and context.rung.role == "confirm":
            raise KeyboardInterrupt
        return CheckResult(True, "pass")

    study = _study(evaluator, checks=(PreflightCheck("pause", before_open),))
    run_study(study, tmp_path / "continuous")
    pause[0] = True
    with pytest.raises(KeyboardInterrupt):
        run_study(study, tmp_path / "resumed")
    pause[0] = False
    run_study(study, tmp_path / "resumed")

    assert (tmp_path / "resumed/ledger.jsonl").read_bytes() == (tmp_path / "continuous/ledger.jsonl").read_bytes()
