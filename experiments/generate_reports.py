#!/usr/bin/env python3
"""Deterministically regenerate all turnquota checked-in reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from turnquota.pipeline import write_reports  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=ROOT / "reports",
        help="Directory to write evidence JSON files into.",
    )
    args = parser.parse_args(argv)
    gate = write_reports(args.reports_dir, seed=args.seed)
    for criterion in gate["criteria"]:
        print(
            f"{criterion['id']} passed={criterion['passed']} "
            f"observed={json.dumps(criterion['observed'], sort_keys=True)}"
        )
    for kill in gate["kill_criteria"]:
        print(
            f"{kill['id']} triggered={kill['triggered']} "
            f"observed={json.dumps(kill['observed'], sort_keys=True)}"
        )
    print(f"gate_passed={gate['gate_passed']}")
    return 0 if gate["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
