"""The command line every draft brief shares: print its sheet, or let a person approve it."""

from __future__ import annotations

import argparse
from collections.abc import Callable

from gepa.oa.study import Brief


def main(build: Callable[..., Brief], argv: list[str] | None = None) -> int:
    """Print the brief sheet, or approve the brief as the named person at a terminal."""
    parser = argparse.ArgumentParser(description="Read or approve a draft Gauntlet brief.")
    parser.add_argument("--sheet", action="store_true", help="print the brief sheet; runs nothing")
    parser.add_argument("--approve", metavar="NAME", help="approve and freeze the brief as this person")
    parser.add_argument("--campaign", default=None, help="the campaign directory, if not the default")
    args = parser.parse_args(argv)
    brief = build() if args.campaign is None else build(args.campaign)
    if args.approve:
        brief.approve(by=args.approve)
        print(f"Approved and frozen by {args.approve}: brief {brief.hash()[:12]} in {brief.campaign}")
        return 0
    print(brief.sheet())
    return 0
