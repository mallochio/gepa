"""A check built from functools.partial: bound values hash by parameter, and the module that defines it is pinned."""

from __future__ import annotations

import functools
import importlib

import pytest

from gepa.oa.study import Arm, CheckResult, Claim, Split, Splits, Study, check, confirm, ladder, screen


def _score(candidate, context):
    return {"score": candidate}


def _over(limit):
    return CheckResult(limit > 0, f"limit {limit}")


def _study(*checks) -> Study:
    return Study(
        name="partial",
        hypothesis="The treatment raises the score.",
        baseline=Arm("baseline", 0.0),
        treatment=Arm("treatment", 0.2),
        evaluator=_score,
        splits=Splits(dev=Split("dev", tuple(range(12))), held_out=Split("held-out", tuple(range(12, 24)))),
        claim=Claim(metric="score", smallest_effect=0.05, expected_seed_sd=0.01),
        ladder=ladder(screen(1), confirm(2), seeds=4, items=12),
        checks=checks,
    )


def test_a_partial_that_binds_a_keyword_hashes_the_value_like_a_positional_one() -> None:
    positive = _study(check("my: limit")(functools.partial(_over, limit=1))).spec_hash()

    assert positive == _study(check("my: limit")(functools.partial(_over, 1))).spec_hash()
    assert positive != _study(check("my: limit")(functools.partial(_over, limit=-1))).spec_hash()
    with pytest.raises(ValueError, match="partial argument 0 is of type object"):
        _study(check("my: limit")(functools.partial(_over, limit=object())))


def test_a_check_built_from_a_partial_hashes_the_project_files_its_function_uses(tmp_path, monkeypatch) -> None:
    package = f"partial_{tmp_path.name}"
    (tmp_path / package).mkdir()
    (tmp_path / package / "__init__.py").write_text("")
    (tmp_path / package / "limits.py").write_text("def within(limit):\n    return limit > 0\n")
    (tmp_path / package / "rules.py").write_text(
        f"from gepa.oa.study import CheckResult\nfrom {package}.limits import within\n\n\n"
        "def allowed(limit):\n    return CheckResult(within(limit), f'limit {limit}')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    rules = importlib.import_module(f"{package}.rules")

    study = _study(check("my: threshold")(functools.partial(rules.allowed, 0)))

    assert f"core: {package}.limits unchanged" in [check.name for check in study.preflight]
