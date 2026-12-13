"""The rules a brief adds to the runner, and the helpers a brief and its rules share.

``admit`` runs before a study writes anything: it refuses an unapproved brief, a study that is not a
variant in a brief's campaign, and a variant that changes the lead's ends, and records each variant the
first time it runs. ``before_rung`` runs before each rung: it holds a variant until ``breadth`` ideas
have screened and until one is promoted, and stops a rung that would overspend the brief's budget.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from gepa.oa.study.campaign import Campaign
from gepa.oa.study.fingerprint import canonical_json, stable_value
from gepa.oa.study.gate_ledger import charged_for_rung
from gepa.oa.study.gates import Verdict
from gepa.oa.study.ledger import Ledger
from gepa.oa.study.verdict import BriefHoldError, StudyResult, _record_verdict

_MEANS = ("name", "treatment", "variant")


def core_of(study: Any) -> Any:
    """Return the core Study behind a DSPy study, or the study itself."""
    return getattr(study, "core", study)


def sha(value: Any) -> str:
    """Return the SHA-256 of a value's canonical JSON."""
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def ends(study: Any) -> dict[str, str]:
    """Return a hash of each part of the spec a variant may not change: everything but its name and treatment."""
    return {key: sha(value) for key, value in core_of(study).spec_payload().items() if key not in _MEANS}


def fixed_problem(candidate: Any, fixed: Mapping[str, Any]) -> str | None:
    """Return how a treatment's settings break the brief's fixed settings, or ``None``."""
    if not fixed:
        return None
    if not isinstance(candidate, Mapping):
        return f"the brief fixes {sorted(fixed)}, so the treatment's settings must be a dict"
    for key, value in fixed.items():
        if key not in candidate or stable_value(candidate[key]) != stable_value(value):
            return f"the brief fixes {key} at {value!r}; this variant sets {candidate.get(key, 'nothing')!r}"
    return None


def ends_problem(study: Any, expected: Mapping[str, str]) -> str | None:
    """Return which of the lead's fixed parts a study changed, or ``None``."""
    changed = sorted(
        key for key, value in {**dict.fromkeys(expected, ""), **ends(study)}.items() if expected.get(key) != value
    )
    if not changed:
        return None
    return (
        f"a variant changes only its treatment arm, but this one changes {', '.join(changed)}. Those belong to "
        "the research lead; ask for a new brief to change them"
    )


def approval_of(record: Ledger) -> dict[str, Any] | None:
    """Return the campaign's approval, if a person approved a brief there."""
    approvals = record.events("approved")
    return approvals[0]["payload"] if approvals else None


def variant_ledger(run_dir: Path) -> Ledger | None:
    """Open a variant's ledger, if it exists."""
    path = run_dir / "ledger.jsonl"
    return Ledger.open(path) if path.is_file() else None


def run_of(campaign: Campaign, ledger: Ledger) -> str:
    """Return a run directory's path relative to its campaign."""
    return ledger.path.parent.resolve().relative_to(campaign.root.resolve()).as_posix()


def admit(study: Any, ledger: Ledger, campaign: Campaign | None) -> None:
    """Refuse a study the campaign's brief does not allow, and record a variant the first time it runs.

    Opening the campaign record also checks it, so a damaged record stops the run before it writes.
    """
    variant = study.variant
    if campaign is None:
        if variant is not None:
            raise ValueError("a variant runs in its brief's campaign; call run_study(study) without a directory")
        return
    with campaign._record() as record:
        approval = approval_of(record)
        if variant is None:
            if approval is not None:
                raise ValueError(
                    "this campaign runs only variants of its approved brief; build one with brief.variant(...)"
                )
            return
        if approval is None:
            raise BriefHoldError(
                "the brief is still a draft. A person approves and freezes it with brief.approve(by=...) at a "
                "terminal; then rerun this command"
            )
        _admit_variant(study, ledger, campaign, record, approval)


def _admit_variant(study: Any, ledger: Ledger, campaign: Campaign, record: Ledger, approval: dict[str, Any]) -> None:
    """Refuse a variant of another brief or with changed ends, and record it the first time it runs."""
    variant = study.variant
    if approval["brief"] != variant.brief:
        raise ValueError(
            f"this variant belongs to brief {variant.brief[:12]}, but the campaign approved {approval['brief'][:12]}"
        )
    problem = fixed_problem(getattr(study.treatment, "candidate", None), approval["fixed"])
    problem = problem or ends_problem(study, approval["ends"])
    if problem is not None:
        raise ValueError(problem)
    spec_hash, name = study.spec_hash(), study.treatment.name
    declared = record.events("variant")
    if any(entry["payload"]["spec_hash"] == spec_hash for entry in declared):
        return
    if any(entry["payload"]["name"] == name for entry in declared):
        raise ValueError(f"another variant is already called {name!r}; give this idea its own name")
    payload = {"name": name, "spec_hash": spec_hash, "run": run_of(campaign, ledger)}
    record.append("variant", {**payload, "reason": variant.reason, "kill_if": variant.kill_if})


def _screened(study: Any, ledger: Ledger, campaign: Campaign, record: Ledger) -> set[str]:
    """Return the names of the variants whose screen rung has a gate decision."""
    screens = {rung.label for rung in study.ladder.rungs if rung.role == "screen"}
    names: set[str] = set()
    here = run_of(campaign, ledger)
    for entry in record.events("variant"):
        payload = entry["payload"]
        run_ledger = ledger if payload["run"] == here else variant_ledger(campaign.root / payload["run"])
        if run_ledger is not None and any(gate["payload"].get("rung") in screens for gate in run_ledger.events("gate")):
            names.add(payload["name"])
    return names


def _spent(ledger: Ledger, campaign: Campaign, record: Ledger) -> float:
    """Return the compute every variant in the campaign has spent."""
    here = run_of(campaign, ledger)
    total = ledger.spent_budget()
    for entry in record.events("variant"):
        if entry["payload"]["run"] != here:
            other = variant_ledger(campaign.root / entry["payload"]["run"])
            total += other.spent_budget() if other is not None else 0.0
    return total


def before_rung(study: Any, ledger: Ledger, rung: Any, campaign: Campaign | None) -> StudyResult | None:
    """Apply the brief's breadth, budget, and promotion rules before a variant's rung runs."""
    if study.variant is None or campaign is None:
        return None
    with campaign._record() as record:
        approval = approval_of(record)
        assert approval is not None
        if rung.role != "screen":
            screened = _screened(study, ledger, campaign, record)
            if len(screened) < approval["breadth"]:
                raise BriefHoldError(
                    f"{len(screened)} of the brief's {approval['breadth']} different ideas have screened, so no idea "
                    f"may run rung {rung.label} yet. Declare and screen more variants, then rerun this command"
                )
        if approval["budget"] is not None:
            needed = _spent(ledger, campaign, record) + rung.full_cost - charged_for_rung(ledger, rung)
            if needed > approval["budget"]:
                reason = f"rung {rung.label} would bring the brief's spending to {needed:.4g}, over its budget {approval['budget']:.4g}"
                return _record_verdict(study, ledger, Verdict.UNAFFORDABLE, reason)
        if rung.role == "confirm":
            promoted = record.events("promoted")
            if not promoted:
                raise BriefHoldError(
                    "only the promoted variant runs the confirm rung. Choose one on development results with "
                    "brief.promote(study, by=...), then rerun this command"
                )
            if promoted[0]["payload"]["spec_hash"] != study.spec_hash():
                reason = f"the brief promoted {promoted[0]['payload']['name']}; one variant faces the held-out data"
                return _record_verdict(study, ledger, Verdict.INADMISSIBLE, reason)
    return None
