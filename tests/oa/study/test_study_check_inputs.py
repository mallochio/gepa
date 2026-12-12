"""Whatever a @check uses is in the spec hash, read when the hash is taken, or the Study refuses to build."""

from __future__ import annotations

import functools
import importlib
import inspect
import random
from dataclasses import replace
from types import ModuleType
from unittest.mock import patch

import pytest

from gepa.oa.study import (
    Arm,
    CheckResult,
    Claim,
    Ledger,
    PreflightCheck,
    Search,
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
from gepa.oa.study.harness import harness_modules
from gepa.oa.study.preflight import HookAdapter, _types

LIMIT = 1


def _score(candidate, context):
    return {"score": candidate + random.Random(context.seed * 7 + int(candidate * 10)).gauss(0.0, 0.003)}


def _study(*checks) -> Study:
    return Study(
        name="inputs",
        hypothesis="The treatment raises the score.",
        baseline=Arm("baseline", 0.0),
        treatment=Arm("treatment", 0.2),
        evaluator=_score,
        splits=Splits(dev=Split("dev", tuple(range(12))), held_out=Split("held-out", tuple(range(12, 24)))),
        claim=Claim(metric="score", smallest_effect=0.05, expected_seed_sd=0.01),
        ladder=ladder(screen(1), confirm(2), seeds=4, items=12),
        checks=checks,
    )


def _capture(config):
    @check("my: config")
    def allowed():
        return CheckResult(next(iter(config.values()))[0] > 0, "config threshold")

    def rebind(new):
        nonlocal config
        config = new

    return allowed, rebind


def _over(limit):
    return CheckResult(limit > 0, f"limit {limit}")


@check("my: global limit")
def _global_limit():
    return CheckResult(LIMIT > 0, f"LIMIT {LIMIT}")


def test_every_kind_of_captured_value_enters_the_hash() -> None:
    hashes = {
        _study(_capture({0: (1,)})[0]).spec_hash(),
        _study(_capture({0: (-1,)})[0]).spec_hash(),
        _study(_capture({"0": (1,)})[0]).spec_hash(),
        _study(_capture({0: [1]})[0]).spec_hash(),
        _study(check("my: limit")(functools.partial(_over, 1))).spec_hash(),
        _study(check("my: limit")(functools.partial(_over, -1))).spec_hash(),
    }

    assert len(hashes) == 6


def test_a_value_changed_after_the_study_is_built_is_refused_on_resume(tmp_path, monkeypatch) -> None:
    allowed, rebind = _capture({"limits": (1,)})
    study = _study(allowed)
    assert run_study(study, tmp_path / "rebind").verdict is Verdict.CONFIRMED
    rebind({"limits": (-1,)})
    with pytest.raises(SpecChangedError):
        run_study(study, tmp_path / "rebind")

    with_global = _study(_global_limit)
    assert run_study(with_global, tmp_path / "global").verdict is Verdict.CONFIRMED
    monkeypatch.setattr(f"{__name__}.LIMIT", -1)
    with pytest.raises(SpecChangedError):
        run_study(with_global, tmp_path / "global")


def test_a_value_with_no_stable_form_or_a_default_argument_is_refused() -> None:
    reference = object()

    @check("my: object")
    def uses_object():
        return CheckResult(reference is not None, "")

    with pytest.raises(ValueError, match="captured 'reference' is of type object"):
        _study(uses_object)
    with pytest.raises(TypeError, match="'limit' would receive the arm's settings"):

        @check("my: default")
        def with_default(limit=1):
            return CheckResult(limit > 0, "")


def test_an_edit_to_gauntlets_check_wrapper_leaves_the_hash_alone() -> None:
    study = _study(_capture({"limits": (1,)})[0])
    before = study.spec_hash()
    source = inspect.getsource

    def padded(target):
        return source(target) + "\n" if target is _types._PlainCheck else source(target)

    with patch("inspect.getsource", side_effect=padded):
        assert study.spec_hash() == before


def test_a_script_in_a_namespace_package_is_named_as_python_imports_it(tmp_path, monkeypatch) -> None:
    (tmp_path / "ns_pkg").mkdir()
    (tmp_path / "ns_pkg" / "launch.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path / "ns_pkg"))
    monkeypatch.syspath_prepend(str(tmp_path))
    script = ModuleType("__main__")
    script.__file__ = str(tmp_path / "ns_pkg" / "launch.py")
    script.__spec__ = None

    assert list(harness_modules([script])) == ["ns_pkg.launch"]


def test_the_dry_run_states_the_claim_and_checks_the_search_seed() -> None:
    @check("my: seed is valid")
    def valid_seed(settings, run):
        return CheckResult(settings != "bad-seed" or run.rung.label != "search-screen", "seed is invalid")

    on_second = ladder(screen(1), screen(2, label="search-screen"), confirm(3), seeds=4, items=12)
    study = replace(_study(valid_seed), treatment=Search(seed="bad-seed", rung="search-screen"), ladder=on_second)
    lines = str(study.check(pilot=False)).splitlines()

    assert lines[1:3] == [
        "  claim        The treatment raises the score.",
        "  metric       score, higher is better; smallest effect 0.05",
    ]
    assert "    FAILED my: seed is valid (search-seed on search-screen): seed is invalid" in lines
    assert "  preflight    a run would end INADMISSIBLE at its first failing check; the pilot did not run" in lines


class _Holder:
    def method(self):
        return CheckResult(True, "")


def test_check_takes_only_a_def_or_a_partial_of_one() -> None:
    for callable_ in (lambda: CheckResult(True, ""), _Holder().method, HookAdapter({})):
        with pytest.raises(TypeError, match="write the check as a def"):
            check("my: not a def")(callable_)
    check("my: partial")(functools.partial(_over, 1))


def test_dict_order_enters_the_hash() -> None:
    first = _study(_capture({"one": (1,), "two": (-1,)})[0]).spec_hash()

    assert first != _study(_capture({"two": (-1,), "one": (1,)})[0]).spec_hash()


def _set_object(state) -> None:
    state[0] = object()


def _set_self_referential(state) -> None:
    state[0] = state


@pytest.mark.parametrize("mutate", [_set_object, _set_self_referential])
def test_a_value_that_becomes_unhashable_mid_run_ends_inadmissible_before_the_split_opens(tmp_path, mutate) -> None:
    state = [1]

    @check("my: state")
    def allowed():
        return CheckResult(state[0] is not None, "")

    def evaluate(candidate, context):
        if context.rung.role == "screen" and candidate > 0:
            mutate(state)
        return _score(candidate, context)

    study = replace(_study(allowed), evaluator=evaluate)
    result = run_study(study, tmp_path)
    ledger = Ledger.open(tmp_path / "ledger.jsonl")

    assert result.verdict is Verdict.INADMISSIBLE
    assert result.reason.startswith("spec can no longer be hashed: check 'my: state' captured 'state'")
    assert ledger.sealed_open_count() == 0


@pytest.mark.parametrize("mutate", [_set_object, _set_self_referential])
def test_a_value_that_becomes_unhashable_before_resume_is_refused_and_writes_nothing(tmp_path, mutate) -> None:
    state = [1]

    @check("my: state")
    def allowed():
        return CheckResult(state[0] is not None, "")

    interrupted = []

    def evaluate(candidate, context):
        if not interrupted:
            interrupted.append(context.rung.label)
            mutate(state)
            raise KeyboardInterrupt
        return _score(candidate, context)

    study = replace(_study(allowed), evaluator=evaluate)
    with pytest.raises(KeyboardInterrupt):
        run_study(study, tmp_path)
    before = (tmp_path / "ledger.jsonl").read_bytes()

    with pytest.raises(SpecChangedError, match="can no longer be hashed"):
        run_study(study, tmp_path)
    assert (tmp_path / "ledger.jsonl").read_bytes() == before


def test_a_check_python_cannot_read_the_source_of_is_refused() -> None:
    namespace = {"check": check, "CheckResult": CheckResult}

    with pytest.raises(TypeError, match="define the check in a file"):
        exec("@check('my: exec')\ndef allowed():\n    return CheckResult(True, '')", namespace)


def test_an_async_check_is_refused_at_the_decorator() -> None:
    with pytest.raises(TypeError, match="async def"):

        @check("my: async")
        async def allowed():
            return CheckResult(True, "")


def test_a_partial_that_binds_a_keyword_hashes_the_value_like_a_positional_one() -> None:
    positive = _study(check("my: limit")(functools.partial(_over, limit=1))).spec_hash()

    assert positive != _study(check("my: limit")(functools.partial(_over, limit=-1))).spec_hash()
    with pytest.raises(ValueError, match="partial argument 'limit' is of type object"):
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


def test_an_old_form_hook_adapter_check_keeps_its_fingerprint() -> None:
    class Legacy(HookAdapter):
        def __call__(self, candidate, context):
            return self.call("preflight", candidate)

    adapter = Legacy({"preflight": lambda candidate: CheckResult(candidate >= 0, "")})
    study = replace(_study(), checks=None, preflight=(PreflightCheck("legacy", adapter),))

    assert study.spec_payload()["preflight"][0]["check"]["config"] is None


def test_a_regular_package_in_a_namespace_package_is_named_as_python_imports_it(tmp_path, monkeypatch) -> None:
    (tmp_path / "ns_pkg" / "nested").mkdir(parents=True)
    (tmp_path / "ns_pkg" / "nested" / "__init__.py").write_text("")
    (tmp_path / "ns_pkg" / "nested" / "launch.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path / "ns_pkg" / "nested"))
    monkeypatch.syspath_prepend(str(tmp_path))
    script = ModuleType("__main__")
    script.__file__ = str(tmp_path / "ns_pkg" / "nested" / "launch.py")
    script.__spec__ = None

    assert list(harness_modules([script])) == ["ns_pkg.nested.launch"]
