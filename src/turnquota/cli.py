"""Command-line interface for turnquota."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from turnquota import __version__
from turnquota.pipeline import write_reports


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="turnquota",
        description=(
            "Verify agent model-call budgets across human approval pauses and fresh turns."
        ),
    )
    parser.add_argument("--version", action="version", version=f"turnquota {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)
    gate = subparsers.add_parser(
        "gate",
        help="Run the bounded experiment twice and write evidence plus the gate report.",
    )
    gate.add_argument("--seed", type=int, default=1729, help="Deterministic fixture seed.")
    gate.add_argument(
        "--report",
        type=Path,
        default=Path("reports/gate.json"),
        help="Path for the computed gate JSON report.",
    )
    gate.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports"),
        help="Directory for checked-in evidence JSON files.",
    )
    return parser


def _print_summary(gate: dict[str, Any], report_path: Path) -> None:
    print(f"turnquota gate: gate_passed={gate['gate_passed']} ({report_path})")
    for criterion in gate["criteria"]:
        print(
            f"  {criterion['id']}: passed={criterion['passed']} "
            f"observed={json.dumps(criterion['observed'], sort_keys=True)}"
        )
    for kill in gate["kill_criteria"]:
        print(
            f"  {kill['id']}: triggered={kill['triggered']} "
            f"observed={json.dumps(kill['observed'], sort_keys=True)}"
        )


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "gate":
        gate = write_reports(
            args.reports_dir,
            seed=args.seed,
            gate_report_path=args.report,
        )
        _print_summary(gate, args.report)
        return 0 if gate["gate_passed"] else 1
    return 2
