"""A brief: the research lead's frozen plan, and the variants researchers try inside it.

The lead fixes the ends: the question, the claim, the data and held-out data, the baseline, the checks,
the ladder, the few settings in ``fixed``, the budget, and ``breadth``. A person approves and freezes
the brief. Researchers own the means: every setting of the treatment arm that is not fixed, including
code passed in the arm's settings; ``open`` says in words what those settings do and where to look. Each idea is a variant, declared with a reason and a kill rule, and
it runs as an ordinary Study in the brief's campaign::

    brief = Brief(study=build_study(), campaign="runs/spacing", fixed={"exposures": 5}, budget=2_000_000,
                  breadth=4, drafted_by="lead agent")
    brief.approve(by="Ana")                     # a person, at a terminal; agents cannot approve
    study = brief.variant(Arm("expanding", {...}), reason="...", kill_if="...")
    run_study(study)                            # in the brief's campaign; dev rungs, then a hold
    brief.learned(study, "expanding gaps learned as badly as massed ones")
    brief.promote(study, by="researcher-3")     # one variant faces the held-out data
    print(brief.sheet())                        # the whole state a fresh researcher needs

The runner adds four rules for a variant: it runs only in its brief's approved campaign and only with
the brief's ends and fixed settings; no variant passes its screen rung until ``breadth`` different ideas
have screened; the campaign's spending stays within the budget; and only the promoted variant runs the
confirm rung. Waiting rules raise ``BriefHoldError`` and write nothing; rerunning the same command resumes.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from gepa.oa.study.brief_rules import (
    approval_of,
    core_of,
    ends,
    ends_problem,
    fixed_problem,
    sha,
    variant_ledger,
)
from gepa.oa.study.brief_sheet import render_brief
from gepa.oa.study.campaign import Campaign
from gepa.oa.study.fingerprint import stable_value
from gepa.oa.study.verdict import BriefHoldError

__all__ = ["Brief", "BriefHoldError", "Variant"]


@dataclass(frozen=True)
class Variant:
    """What makes a Study one researcher's idea under a brief: the brief, the reason, and the kill rule."""

    brief: str
    reason: str
    kill_if: str
    fixed: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)
    ends: Mapping[str, str] = field(default_factory=dict, compare=False, repr=False)
    campaign: Path | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        """Require a reason and a kill rule, written before any result exists."""
        if not self.reason.strip():
            raise ValueError("a variant needs a reason: why this idea might beat the baseline")
        if not self.kill_if.strip():
            raise ValueError("a variant needs kill_if: the result that would end this idea, written before it runs")

    def payload(self) -> dict[str, str]:
        """Return the hashed part: the brief, the reason, and the kill rule."""
        return {"brief": self.brief, "reason": self.reason, "kill_if": self.kill_if}

    def validate(self, study: Any) -> None:
        """Reject a variant that changes a fixed setting or any of the lead's ends."""
        problem = fixed_problem(getattr(study.treatment, "candidate", None), self.fixed)
        problem = problem or (ends_problem(study, self.ends) if self.ends else None)
        if problem is not None:
            raise ValueError(problem)


@dataclass(frozen=True)
class Brief:
    """The lead's frozen plan for one question, and the campaign every variant of it runs in."""

    study: Any
    campaign: str | Path
    fixed: Mapping[str, Any] = field(default_factory=dict)
    budget: float | None = None
    breadth: int = 1
    drafted_by: str = ""
    open: str = ""

    def __post_init__(self) -> None:
        """Reject a brief whose own first idea breaks its fixed settings, or an impossible budget or breadth."""
        if hasattr(self.study, "core"):
            raise TypeError("a Brief takes a core gepa.oa.study.Study; DSPy studies are not supported yet")
        if self.breadth < 1:
            raise ValueError(f"breadth must be at least 1, got {self.breadth}")
        if self.budget is not None and self.budget <= 0:
            raise ValueError(f"budget must be positive when set, got {self.budget}")
        problem = fixed_problem(getattr(core_of(self.study).treatment, "candidate", None), self.fixed)
        if problem is not None:
            raise ValueError(f"the brief's own treatment: {problem}")

    @property
    def name(self) -> str:
        """Return the question's name, from the lead's study."""
        return core_of(self.study).name

    def hash(self) -> str:
        """Return the SHA-256 of the whole brief: the lead's study, fixed settings, budget, breadth, and drafter."""
        return sha(
            {
                "study": core_of(self.study).spec_payload(),
                "fixed": stable_value(dict(self.fixed)),
                "budget": self.budget,
                "breadth": self.breadth,
                "drafted_by": self.drafted_by,
                **({"open": self.open} if self.open else {}),
            }
        )

    def _record(self) -> Any:
        """Return the campaign record, locked."""
        return Campaign(self.campaign)._record()

    @property
    def approved_by(self) -> str | None:
        """Return who approved and froze this brief, or ``None`` while it is a draft."""
        if not (Path(self.campaign) / "campaign.jsonl").is_file():
            return None
        with self._record() as record:
            approval = approval_of(record)
        return approval["approved_by"] if approval and approval["brief"] == self.hash() else None

    def approve(self, by: str) -> None:
        """Approve and freeze the brief as a person at a terminal; agent approval is not supported yet."""
        if not by.strip():
            raise ValueError("approve(by=...) needs the approver's name")
        if not sys.stdin.isatty():
            raise PermissionError(
                "a person approves a brief at an interactive terminal; agent approval is not supported yet"
            )
        digest = self.hash()
        print(self.sheet())
        typed = input(f"Type the first 8 characters of the brief hash ({digest[:8]}) to approve and freeze it: ")
        if typed.strip() != digest[:8]:
            raise PermissionError("the typed hash does not match, so the brief stays a draft")
        self._freeze(digest, by)

    def _freeze(self, digest: str, by: str) -> None:
        """Record the approval in the campaign, unless the campaign already approved a different brief."""
        with self._record() as record:
            approval = approval_of(record)
            if approval is not None and approval["brief"] != digest:
                raise ValueError(
                    f"this campaign already holds the approved brief {approval['brief'][:12]}; a campaign answers "
                    "one brief. Approve a changed brief in a new campaign directory"
                )
            if approval is None:
                frozen = {"brief": digest, "ends": ends(self.study), "fixed": stable_value(dict(self.fixed))}
                plan = {"budget": self.budget, "breadth": self.breadth}
                record.append("approved", {**frozen, **plan, "drafted_by": self.drafted_by, "approved_by": by})

    def variant(self, treatment: Any, *, reason: str, kill_if: str) -> Any:
        """Return a Study of one idea: the lead's study with this treatment, a reason, and a kill rule."""
        marker = Variant(self.hash(), reason, kill_if, dict(self.fixed), ends(self.study), Path(self.campaign))
        name = f"{self.name}--{getattr(treatment, 'name', 'variant')}"
        return replace(self.study, name=name, treatment=treatment, variant=marker)

    def learned(self, study: Any, note: str) -> None:
        """Record what a variant taught, most often why its kill rule fired; the sheet lists every note."""
        if not note.strip():
            raise ValueError("a learned note must not be empty")
        core = self._own(study)
        with self._record() as record:
            record.append("learned", {"name": core.treatment.name, "spec_hash": core.spec_hash(), "note": note})

    def promote(self, study: Any, *, by: str) -> None:
        """Choose the one variant that faces the held-out data, after its last development rung passed."""
        core = self._own(study)
        spec_hash = core.spec_hash()
        with self._record() as record:
            promoted = record.events("promoted")
            if promoted:
                if promoted[0]["payload"]["spec_hash"] == spec_hash:
                    return
                raise ValueError(
                    f"this brief already promoted {promoted[0]['payload']['name']}; one variant faces the held-out data"
                )
            runs = {entry["payload"]["spec_hash"]: entry["payload"]["run"] for entry in record.events("variant")}
            if spec_hash not in runs:
                raise ValueError("this variant has not run in the brief's campaign yet")
            rungs = core.ladder.rungs
            if len(rungs) > 1:
                ledger = variant_ledger(Path(self.campaign) / runs[spec_hash])
                last_dev = rungs[-2].label
                passed = ledger is not None and any(
                    entry["payload"].get("rung") == last_dev and entry["payload"].get("action") == "promote"
                    for entry in ledger.events("gate")
                )
                if not passed:
                    raise ValueError(f"a variant is promoted only after its {last_dev} rung passed on development data")
            record.append("promoted", {"name": core.treatment.name, "spec_hash": spec_hash, "by": by})

    def _own(self, study: Any) -> Any:
        """Return the core of a study that is a variant of this brief, or raise."""
        core = core_of(study)
        if core.variant is None or core.variant.brief != self.hash():
            raise ValueError("this study is not a variant of this brief; build it with brief.variant(...)")
        return core

    def sheet(self) -> str:
        """Return the brief and its campaign so far as one Markdown page; it runs nothing."""
        return render_brief(self)
