#!/usr/bin/env python3
"""Recompute the turnquota gate from checked-in evidence and emit reports/gate.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from turnquota.gate import (  # noqa: E402
    EvidenceError,
    canonical_json,
    compute_gate,
    load_evidence,
)


def _print_result(gate: dict) -> None:
    print(f"gate_passed={gate['gate_passed']}")
    for criterion in gate["criteria"]:
        print(
            f"{criterion['id']} passed={criterion['passed']} "
            f"observed={json.dumps(criterion['observed'], sort_keys=True)} "
            f"threshold={criterion['threshold']}"
        )
    for kill in gate["kill_criteria"]:
        print(
            f"{kill['id']} triggered={kill['triggered']} "
            f"observed={json.dumps(kill['observed'], sort_keys=True)}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=ROOT / "reports",
        help="Directory containing checked-in evidence JSON files.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that reports/gate.json is fresh and passing without rewriting it.",
    )
    args = parser.parse_args(argv)

    try:
        evidence = load_evidence(args.reports_dir)
        gate = compute_gate(evidence)
    except EvidenceError as exc:
        print(f"gate evidence error: {exc}", file=sys.stderr)
        return 2

    rendered = canonical_json(gate)
    gate_path = args.reports_dir / "gate.json"
    if args.check:
        if not gate_path.is_file():
            print(f"missing gate report: {gate_path}", file=sys.stderr)
            return 2
        if gate_path.read_text(encoding="utf-8") != rendered:
            print(
                f"stale or tampered gate report: {gate_path} differs from recomputation",
                file=sys.stderr,
            )
            return 2
        _print_result(gate)
        if not gate["gate_passed"]:
            print("gate failed", file=sys.stderr)
            return 1
        print("gate fresh and passed")
        return 0

    gate_path.write_text(rendered, encoding="utf-8")
    _print_result(gate)
    return 0 if gate["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
