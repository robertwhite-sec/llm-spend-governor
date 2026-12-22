"""Command line interface for llm-spend-governor."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from typing import Sequence

from .core import SpendGovernor, VendorStatus
from .state import StateError


def _iso_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an ISO date (YYYY-MM-DD)") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spend-governor",
        description="Show per-vendor daily spend pacing and limits.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    status = subparsers.add_parser("status", help="show current vendor budgets and spend")
    status.add_argument(
        "--state",
        default=None,
        help="path to the JSON state file (default: $SPEND_GOVERNOR_STATE or ~/.local/state/llm-spend-governor/state.json)",
    )
    status.add_argument(
        "--today",
        type=_iso_date,
        default=None,
        help="date to evaluate in YYYY-MM-DD form (default: today in --tz)",
    )
    status.add_argument(
        "--tz",
        default=None,
        metavar="IANA_NAME",
        help="IANA timezone used for today when --today is omitted (default: local time)",
    )
    status.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="emit JSON instead of a table",
    )
    return parser


def _format_table(statuses: Sequence[VendorStatus]) -> str:
    headers = (
        "VENDOR",
        "STATE",
        "SPENT TODAY",
        "DAILY BUDGET",
        "% BUDGET",
        "REMAINING",
        "RENEWS",
        "DAYS",
    )
    rows = [
        [
            status.vendor,
            status.label.upper(),
            f"{status.spent_today:.2f}",
            f"{status.daily_budget:.2f}",
            f"{status.percent_of_budget:.1f}%",
            f"{status.remaining_today:.2f}",
            status.renewal_date.isoformat(),
            str(status.days_to_renewal),
        ]
        for status in statuses
    ]
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    lines = ["  ".join(header.ljust(widths[index]) for index, header in enumerate(headers))]
    lines.append("  ".join("-" * width for width in widths))
    for row in rows:
        lines.append("  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row)))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "status":
        try:
            governor = SpendGovernor(args.state, tz=args.tz)
            statuses = governor.status_all(today=args.today)
        except (StateError, ValueError) as exc:
            print(f"spend-governor: error: {exc}", file=sys.stderr)
            return 1
        if args.json_output:
            print(json.dumps([status.as_dict() for status in statuses], indent=2, sort_keys=True))
        elif not statuses:
            print("No vendors configured.")
        else:
            print(_format_table(statuses))
        return 0
    parser.print_help()
    return 2
