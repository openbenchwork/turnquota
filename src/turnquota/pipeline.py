"""Deterministic experiment pipeline and report writer."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import Any

from turnquota.gate import (
    RUN_SCHEMA,
    canonical_json,
    compute_gate,
    extract_views,
    load_evidence,
)
from turnquota.harness import run_native_matrix, run_repaired_matrix
from turnquota.witnesses import (
    compare_framework_integrity,
    run_witnesses,
    snapshot_framework_integrity,
)

PINNED_PACKAGES = ("langchain", "langchain-core", "langgraph")


def installed_versions() -> dict[str, str]:
    """Read exact installed versions of the pinned real framework packages."""

    return {package: importlib.metadata.version(package) for package in PINNED_PACKAGES}


def run_experiment(seed: int) -> dict[str, Any]:
    """Run the full bounded experiment once on fresh framework instances."""

    before = snapshot_framework_integrity()
    native_schedules = run_native_matrix(seed)
    repaired_schedules = run_repaired_matrix(seed)
    witnesses = run_witnesses(seed)
    after = snapshot_framework_integrity()
    return {
        "schema": RUN_SCHEMA,
        "seed": seed,
        "pinned_versions": installed_versions(),
        "native_schedules": native_schedules,
        "repaired_schedules": repaired_schedules,
        "witnesses": witnesses,
        "monkeypatch_audit": compare_framework_integrity(before, after),
    }


def write_reports(
    reports_dir: Path, seed: int = 1729, gate_report_path: Path | None = None
) -> dict[str, Any]:
    """Generate two independent canonical runs, views, and the computed gate report."""

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    run_a = run_experiment(seed)
    run_b = run_experiment(seed)
    (reports_dir / "run_a.json").write_text(canonical_json(run_a), encoding="utf-8")
    (reports_dir / "run_b.json").write_text(canonical_json(run_b), encoding="utf-8")

    schedules_view, witnesses_view = extract_views(run_a)
    (reports_dir / "schedules.json").write_text(
        canonical_json(schedules_view), encoding="utf-8"
    )
    (reports_dir / "witnesses.json").write_text(
        canonical_json(witnesses_view), encoding="utf-8"
    )

    evidence = load_evidence(reports_dir)
    gate = compute_gate(evidence)
    gate_path = Path(gate_report_path) if gate_report_path else reports_dir / "gate.json"
    gate_path.parent.mkdir(parents=True, exist_ok=True)
    gate_path.write_text(canonical_json(gate), encoding="utf-8")
    return gate
