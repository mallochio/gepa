"""Runner for confirm and search-then-confirm studies.

The runner resolves a search treatment before the ladder, then walks the rungs
in order, running preflights, budget and power checks, and seed batches that
extend up to each rung's seed cap. The first screen is the only rung that may
kill for a small effect. The confirm rung opens the sealed split once and makes
the claim. Runs are appended to a hash-chained ledger, and resuming skips
completed runs.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from gepa.oa.study.brief_rules import admit, before_rung
from gepa.oa.study.campaign import Campaign
from gepa.oa.study.checks import _budget_stop, _power_stop, _run_preflight, crash_verdict
from gepa.oa.study.deciding import decide
from gepa.oa.study.extension import extend_target, run_seeds
from gepa.oa.study.gate_ledger import last_gate_payload, terminal_gate
from gepa.oa.study.gates import Verdict
from gepa.oa.study.ledger import Ledger, MemoryLedger
from gepa.oa.study.referee import RefereeError
from gepa.oa.study.registration import _ensure_registration, exclusive_run, open_ledger
from gepa.oa.study.run_boundary import run_one
from gepa.oa.study.rung_gate import _apply_gate
from gepa.oa.study.search_runner import _resolve_treatment
from gepa.oa.study.spec import Arm, Study
from gepa.oa.study.synthetic import Rung
from gepa.oa.study.verdict import StudyResult, _record_verdict, result_from_ledger, spec_change
from gepa.optimize_anything import optimize_anything

__all__ = ["StudyResult", "run_on_ledger", "run_study"]


def _previous_crash(study: Study, ledger: Ledger, existing_runs: dict[str, dict[str, Any]]) -> StudyResult | None:
    """Reject a ledger that already contains a crashed run."""
    for payload in existing_runs.values():
        if payload.get("status") == "crashed":
            return crash_verdict(study, ledger, payload)
    return None


def _sealed_split(
    study: Study, ledger: Ledger, rung: Rung, claim: Callable[[], None] = lambda: None
) -> StudyResult | None:
    """Open the sealed confirm split once, or reject a repeat opening."""
    if rung.role != "confirm":
        return None
    opens = ledger.events("sealed_open")
    if len(opens) > 1:
        return _record_verdict(study, ledger, Verdict.INADMISSIBLE, "confirm split opened more than once")
    release = getattr(study.splits.held_out, "release", None)
    if not opens:
        _, changed = spec_change(study, ledger)
        if changed is not None:
            return _record_verdict(study, ledger, Verdict.INADMISSIBLE, changed)
        claim()
        refused = _released(study, ledger, release)
        if refused is not None:
            return refused
        ledger.append(
            "sealed_open",
            {"split": "confirm", "fingerprint": study.splits.confirm.fingerprint, "rung": rung.label},
        )
    elif opens[0]["payload"].get("split") != "confirm":
        return _record_verdict(study, ledger, Verdict.INADMISSIBLE, "sealed split is not the confirm split")
    else:
        return _released(study, ledger, release)
    return None


def _released(study: Study, ledger: Ledger, release: Callable[[str], None] | None) -> StudyResult | None:
    """Fetch the held-out items from an outside referee, if one keeps them; a refusal ends the study."""
    if release is None:
        return None
    try:
        release(study.spec_hash())
    except RefereeError as exc:
        if not exc.refused:
            raise
        return _record_verdict(study, ledger, Verdict.INADMISSIBLE, str(exc))
    return None


def _rung_gated(ledger: Ledger, rung: Rung) -> bool:
    """Return whether a rung is finished, treating an extendable EXTEND as unfinished."""
    payload = last_gate_payload(ledger, rung)
    if payload is None:
        return False
    return not (payload.get("action") == "extend" and rung.cap > rung.seeds)


def _prepare_rung(
    study: Study, ledger: Ledger, rung: Rung, arms: tuple[Arm, ...], campaign: Campaign | None
) -> StudyResult | None:
    """Run preflights, budget and power stops, and the sealed split for one rung."""
    for arm in arms:
        preflight = _run_preflight(study, ledger, rung, arm)
        if preflight is not None:
            return preflight
    stage = f"checking the budget and power before rung {rung.label}"
    stopped = decide(ledger, stage, lambda: _budget_stop(study, ledger, rung) or _power_stop(study, ledger, rung))
    if stopped is not None:
        return stopped
    if campaign is None or rung.role != "confirm":
        return _sealed_split(study, ledger, rung)
    return campaign.gate(study, ledger, lambda claim: _sealed_split(study, ledger, rung, claim))


def _run_rung(
    study: Study,
    ledger: Ledger,
    rung: Rung,
    rung_index: int,
    arms: tuple[Arm, ...],
    existing_runs: dict[str, dict[str, Any]],
    campaign: Campaign | None,
) -> StudyResult | None:
    """Run one rung's seeds, extension, and gate."""
    if _rung_gated(ledger, rung):
        gate = decide(ledger, f"reading the gate at rung {rung.label}", partial(terminal_gate, ledger, rung))
        return _record_verdict(study, ledger, *gate) if gate is not None else None
    ready = before_rung(study, ledger, rung, campaign) or _prepare_rung(study, ledger, rung, arms, campaign)
    if ready is not None:
        return ready
    one = lambda arm, seed: run_one(study, ledger, rung, arm, seed, existing_runs)
    target = rung.seeds
    while True:
        outcome = run_seeds(arms, target, one, first_seed=study.ladder.first_seed)
        if outcome is not None:
            return outcome
        stage = f"deciding the gate at rung {rung.label}"
        outcome = decide(ledger, stage, partial(_apply_gate, study, ledger, rung, rung_index, seeds_run=target))
        if outcome is not None:
            return outcome
        next_target = decide(ledger, stage, partial(extend_target, ledger, rung, target))
        if next_target is None:
            return None
        target = next_target


def run_study(study: Study, run_dir: str | Path | None = None, *, campaign: str | Path | None = None) -> StudyResult:
    """Run or resume a study and return its verdict; ``campaign=`` runs it in that campaign's directory for the spec.

    A variant of a brief runs in its brief's campaign, so pass neither.
    """
    if study.variant is not None and run_dir is None and campaign is None:
        campaign = study.variant.campaign
    path, joined = Campaign.locate(study, run_dir, campaign)
    path.mkdir(parents=True, exist_ok=True)
    with exclusive_run(path / "ledger.jsonl"):
        ledger, error = open_ledger(path / "ledger.jsonl")
        if ledger is None:
            assert error is not None
            return error
        return _run_on_ledger(study, ledger, path, joined)


def run_on_ledger(study: Study, ledger: Ledger, path: Path, campaign: Campaign | None = None) -> StudyResult:
    """Run or resume a study on a ledger, under its run directory's lock when it is on disk."""
    if isinstance(ledger, MemoryLedger):
        return _run_on_ledger(study, ledger, path, campaign)
    with exclusive_run(ledger.path):
        fresh, error = open_ledger(ledger.path)
        if fresh is None:
            assert error is not None
            return error
        ledger.entries = fresh.entries
        return _run_on_ledger(study, ledger, path, campaign)


def _run_on_ledger(study: Study, ledger: Ledger, path: Path, campaign: Campaign | None) -> StudyResult:
    """Run or resume a study on a ledger the caller has locked (or a memory ledger)."""
    if ledger.last("verdict") is None:
        admit(study, ledger, campaign)
    registration = _ensure_registration(study, ledger)
    if registration is not None:
        return registration
    if ledger.last("verdict") is not None:
        if campaign is not None:
            campaign.catch_up(study, ledger)
        return result_from_ledger(ledger)
    refused = campaign.gate(study, ledger) if campaign is not None else None
    if refused is not None:
        return refused
    existing_runs = ledger.run_records()
    crash = _previous_crash(study, ledger, existing_runs)
    if crash is not None:
        return crash
    treatment, search_result = _resolve_treatment(study, ledger, path, optimize_anything)
    if search_result is not None:
        return search_result
    if treatment is None:
        return _record_verdict(study, ledger, Verdict.INADMISSIBLE, "search produced no treatment arm")
    arms = (study.baseline, treatment)
    for rung_index, rung in enumerate(study.ladder.rungs):
        outcome = _run_rung(study, ledger, rung, rung_index, arms, existing_runs, campaign)
        if outcome is not None:
            return outcome
    return _record_verdict(study, ledger, Verdict.INCONCLUSIVE, "ladder ended without a terminal rung")
