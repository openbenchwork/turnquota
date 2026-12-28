"""Automated gate recomputation from checked-in evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from turnquota.harness import (
    CAPS,
    INTERRUPT_MODES,
    NATIVE_SCOPES,
    WORKLOADS,
    classify_native_outcome,
    schedule_demand,
)

CLASSIFIED_OUTCOMES = {
    "within_budget",
    "run_scoped_hitl_overrun",
    "thread_second_turn_false_denial",
    "other_budget_violation",
}
EXPECTED_GRID = [
    (cap, interrupts, workload, scope)
    for cap in CAPS
    for interrupts in INTERRUPT_MODES
    for workload in WORKLOADS
    for scope in NATIVE_SCOPES
]
EXPECTED_WITNESS_CLASSES = (
    "run_scoped_hitl_overrun",
    "thread_second_turn_false_denial",
)
RUN_SCHEMA = "turnquota.experiment.v1"


class EvidenceError(ValueError):
    """Raised when checked-in evidence is missing or malformed."""


def canonical_json(obj: Any) -> str:
    """Stable canonical JSON used for checked-in reports and equality checks."""

    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def extract_views(artifact: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Derive the human-readable schedule and witness views from a run artifact."""

    schedules = {
        "seed": artifact["seed"],
        "pinned_versions": artifact["pinned_versions"],
        "native_schedules": artifact["native_schedules"],
        "repaired_schedules": artifact["repaired_schedules"],
    }
    witnesses = artifact["witnesses"]
    return schedules, witnesses


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvidenceError(message)


def validate_run_artifact(artifact: Any, label: str) -> None:
    """Validate structure of a run artifact; fail closed on missing fields."""

    _require(isinstance(artifact, dict), f"{label}: artifact is not an object")
    _require(
        artifact.get("schema") == RUN_SCHEMA,
        f"{label}: unexpected schema {artifact.get('schema')!r}",
    )
    _require(
        isinstance(artifact.get("seed"), int),
        f"{label}: seed must be an integer",
    )
    versions = artifact.get("pinned_versions")
    _require(isinstance(versions, dict), f"{label}: missing pinned_versions")
    for package in ("langchain", "langchain-core", "langgraph"):
        _require(
            isinstance(versions.get(package), str) and bool(versions[package]),
            f"{label}: missing pinned version for {package}",
        )
    for key in ("native_schedules", "repaired_schedules"):
        _require(
            isinstance(artifact.get(key), list),
            f"{label}: {key} must be a list",
        )
    witness_block = artifact.get("witnesses")
    _require(
        isinstance(witness_block, dict)
        and isinstance(witness_block.get("classes"), list),
        f"{label}: missing witnesses.classes",
    )
    audit = artifact.get("monkeypatch_audit")
    _require(
        isinstance(audit, dict)
        and isinstance(audit.get("violations"), list)
        and isinstance(audit.get("monkeypatch_violations"), int),
        f"{label}: missing monkeypatch_audit",
    )

    for row in artifact["native_schedules"]:
        _require(isinstance(row, dict), f"{label}: native row not an object")
        for key in (
            "cap",
            "interrupts",
            "workload",
            "native_scope",
            "turn1_demand",
            "turn2_demand",
            "status",
            "turn1_calls",
            "turn2_calls",
            "model_entries_total",
            "turn1_actions",
            "turn2_actions",
            "approvals",
            "interrupt_resumes",
            "retried_requests",
            "duplicate_actions",
            "counter_trace_events",
            "counter_last_event_thread",
            "counter_state_total",
            "counter_turn1_state",
            "counter_trace_ok",
            "outcome_class",
        ):
            _require(key in row, f"{label}: native row missing {key}")

    for row in artifact["repaired_schedules"]:
        _require(isinstance(row, dict), f"{label}: repaired row not an object")
        for key in (
            "cap",
            "interrupts",
            "workload",
            "native_scope",
            "turn1_demand",
            "turn2_demand",
            "status",
            "turn1_calls",
            "turn2_calls",
            "model_entries_total",
            "turn1_actions",
            "turn2_actions",
            "approvals",
            "interrupt_resumes",
            "retried_requests",
            "duplicate_actions",
            "expected_turn1_calls",
            "expected_turn2_calls",
            "turn1_counter",
            "turn2_counter",
            "counter_trace_ok",
            "repair_ok",
        ):
            _require(key in row, f"{label}: repaired row missing {key}")

    for entry in witness_block["classes"]:
        _require(isinstance(entry, dict), f"{label}: witness class not an object")
        for key in (
            "failure_class",
            "witness",
            "search_runs",
            "smaller_candidates_tested",
            "smaller_candidates_triggered",
            "minimality_verified",
            "observed_signature",
            "replay_signature",
            "replay_ok",
        ):
            _require(key in entry, f"{label}: witness entry missing {key}")
        _require(
            isinstance(entry["search_runs"], list),
            f"{label}: witness search_runs must be a list",
        )
        for search_run in entry["search_runs"]:
            _require(
                isinstance(search_run, dict),
                f"{label}: witness search run not an object",
            )
            for key in (
                "cap",
                "interrupts",
                "native_scope",
                "turn1_demand",
                "turn2_demand",
                "turn1_calls",
                "turn2_calls",
                "triggered",
                "retried_requests",
                "duplicate_actions",
            ):
                _require(
                    key in search_run,
                    f"{label}: witness search run missing {key}",
                )
        for sig_key in ("observed_signature", "replay_signature"):
            sig = entry[sig_key]
            if sig is not None:
                _require(
                    isinstance(sig, dict)
                    and "failure_detected" in sig
                    and "retried_requests" in sig
                    and "duplicate_actions" in sig,
                    f"{label}: invalid {sig_key}",
                )


def load_evidence(reports_dir: Path) -> dict[str, Any]:
    """Load and cross-check the checked-in evidence files."""

    reports_dir = Path(reports_dir)
    paths = {
        "run_a.json": reports_dir / "run_a.json",
        "run_b.json": reports_dir / "run_b.json",
        "schedules.json": reports_dir / "schedules.json",
        "witnesses.json": reports_dir / "witnesses.json",
    }
    raw: dict[str, bytes] = {}
    for name, path in paths.items():
        _require(path.is_file(), f"missing evidence file: {path}")
        raw[name] = path.read_bytes()

    try:
        objects = {
            name: json.loads(content.decode("utf-8"))
            for name, content in raw.items()
        }
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        msg = f"invalid evidence JSON: {exc}"
        raise EvidenceError(msg) from exc

    run_a = objects["run_a.json"]
    run_b = objects["run_b.json"]
    validate_run_artifact(run_a, "run_a.json")
    validate_run_artifact(run_b, "run_b.json")

    schedules_view, witnesses_view = extract_views(run_a)
    _require(
        objects["schedules.json"] == schedules_view,
        "schedules.json is stale or inconsistent with run_a.json",
    )
    _require(
        objects["witnesses.json"] == witnesses_view,
        "witnesses.json is stale or inconsistent with run_a.json",
    )

    hashes = {
        name: hashlib.sha256(content).hexdigest()
        for name, content in raw.items()
    }
    return {
        "run_a": run_a,
        "run_b": run_b,
        "run_a_raw": raw["run_a.json"],
        "run_b_raw": raw["run_b.json"],
        "views": {
            "schedules.json": objects["schedules.json"],
            "witnesses.json": objects["witnesses.json"],
        },
        "evidence_sha256": hashes,
    }


def _native_observed(artifact: dict[str, Any]) -> dict[str, Any]:
    rows = artifact["native_schedules"]
    grid_keys = set(EXPECTED_GRID)
    complete_keys = {
        (
            row["cap"],
            row["interrupts"],
            row["workload"],
            row["native_scope"],
        )
        for row in rows
        if row["status"] == "complete"
    }
    schedules = len(complete_keys & grid_keys)

    unclassified = 0
    counter_mismatches = 0
    for row in rows:
        recomputed = classify_native_outcome(row)
        if recomputed is None or row["outcome_class"] != recomputed or recomputed not in CLASSIFIED_OUTCOMES:
            unclassified += 1

        total = row["model_entries_total"]
        trace_ok = (
            isinstance(row["counter_trace_ok"], bool)
            and row["counter_trace_ok"]
            and total == row["turn1_calls"] + row["turn2_calls"]
            and row["counter_trace_events"] == total
            and row["counter_last_event_thread"] == total
            and row["counter_state_total"] == total
            and row["counter_turn1_state"] == row["turn1_calls"]
        )
        if not trace_ok:
            counter_mismatches += 1

    hitl_run_overrun_caps = sorted(
        {
            row["cap"]
            for row in rows
            if row["interrupts"] == "hitl"
            and row["native_scope"] == "run"
            and row["workload"] == "over_limit"
            and row["turn1_demand"] == row["cap"] + 2
            and row["turn1_calls"] > row["cap"]
        }
    )
    thread_false_denial_caps = sorted(
        {
            row["cap"]
            for row in rows
            if row["native_scope"] == "thread"
            and row["turn1_demand"] >= row["cap"]
            and row["turn1_calls"] >= row["cap"]
            and row["turn2_demand"] == 1
            and row["turn2_calls"] == 0
        }
    )
    plain_run_overruns = sum(
        1
        for row in rows
        if row["interrupts"] == "plain"
        and row["native_scope"] == "run"
        and (
            row["turn1_calls"] > row["cap"]
            or row["turn2_calls"] > min(row["turn2_demand"], row["cap"])
        )
    )
    return {
        "schedules": schedules,
        "unclassified_runs": unclassified,
        "counter_trace_mismatches": counter_mismatches,
        "hitl_run_overrun_caps": hitl_run_overrun_caps,
        "thread_false_denial_caps": thread_false_denial_caps,
        "plain_run_overruns": plain_run_overruns,
    }


def _repaired_observed(artifact: dict[str, Any]) -> dict[str, Any]:
    rows = artifact["repaired_schedules"]
    by_key = {}
    for row in rows:
        key = (
            row["cap"],
            row["interrupts"],
            row["workload"],
            row["native_scope"],
        )
        by_key[key] = row

    repaired_schedules = 0
    repair_excess_calls = 0
    repair_false_denials = 0
    for cap, interrupts, workload, scope in EXPECTED_GRID:
        demand = schedule_demand(cap, workload)
        expected_turn1 = min(demand, cap)
        row = by_key.get((cap, interrupts, workload, scope))
        if row is None:
            continue
        row_ok = (
            row["framework"] == "repaired"
            and row["status"] == "complete"
            and row["turn1_demand"] == demand
            and row["turn2_demand"] == 1
            and row["turn1_calls"] == expected_turn1
            and row["turn2_calls"] == 1
            and row["expected_turn1_calls"] == expected_turn1
            and row["expected_turn2_calls"] == 1
            and row["counter_trace_ok"] is True
            and row["turn1_counter"] == row["turn1_calls"]
            and row["turn2_counter"] == row["turn2_calls"]
            and row["repair_ok"] is True
        )
        if row_ok:
            repaired_schedules += 1
        if row["turn1_calls"] > expected_turn1 or row["turn2_calls"] > 1:
            repair_excess_calls += 1
        if row["turn2_calls"] == 0:
            repair_false_denials += 1
    return {
        "repaired_schedules": repaired_schedules,
        "repair_excess_calls": repair_excess_calls,
        "repair_false_denials": repair_false_denials,
    }


def _witness_observed(artifact: dict[str, Any]) -> dict[str, Any]:
    entries = {
        entry["failure_class"]: entry
        for entry in artifact["witnesses"]["classes"]
    }
    minimal_witness_classes = 0
    witness_replay_failures = 0
    for failure_class in EXPECTED_WITNESS_CLASSES:
        entry = entries.get(failure_class)
        if entry is None:
            witness_replay_failures += 1
            continue
        observed = entry.get("observed_signature")
        replay = entry.get("replay_signature")
        replay_ok = bool(
            isinstance(observed, dict)
            and isinstance(replay, dict)
            and observed == replay
            and observed.get("failure_detected") is True
            and replay.get("failure_detected") is True
            and entry.get("replay_ok") is True
            and entry.get("minimality_verified") is True
            and entry.get("smaller_candidates_triggered") == 0
            and isinstance(entry.get("witness"), dict)
        )
        if not replay_ok:
            witness_replay_failures += 1
        if replay_ok:
            minimal_witness_classes += 1
    return {
        "minimal_witness_classes": minimal_witness_classes,
        "witness_replay_failures": witness_replay_failures,
    }


def _kill_observed(evidence: dict[str, Any]) -> dict[str, Any]:
    run_a = evidence["run_a"]
    rows = run_a["native_schedules"] + run_a["repaired_schedules"]

    # Failure-class reproduction against the real pinned framework.
    run_hitl_overruns = sum(
        1
        for row in run_a["native_schedules"]
        if row["interrupts"] == "hitl"
        and row["native_scope"] == "run"
        and row["turn1_calls"] > row["cap"]
    )
    thread_false_denials = sum(
        1
        for row in run_a["native_schedules"]
        if row["native_scope"] == "thread"
        and row["turn1_calls"] >= row["cap"]
        and row["turn2_calls"] == 0
    )
    class_a_reproduced = run_hitl_overruns > 0
    class_b_reproduced = thread_false_denials > 0
    k1_triggered = not (class_a_reproduced and class_b_reproduced)

    # Retry / duplicate action audit across every real run in the evidence.
    retried_requests = sum(int(row["retried_requests"]) for row in rows)
    duplicate_actions = sum(int(row["duplicate_actions"]) for row in rows)
    for entry in run_a["witnesses"]["classes"]:
        for search_run in entry["search_runs"]:
            retried_requests += int(search_run["retried_requests"])
            duplicate_actions += int(search_run["duplicate_actions"])
        replay = entry.get("replay_signature")
        if isinstance(replay, dict):
            retried_requests += int(replay.get("retried_requests", 0))
            duplicate_actions += int(replay.get("duplicate_actions", 0))
    k2_triggered = (retried_requests + duplicate_actions) > 0

    # Monkeypatch and repair completeness audit.
    audit = run_a["monkeypatch_audit"]
    monkeypatch_violations = max(
        len(audit["violations"]), int(audit["monkeypatch_violations"])
    )
    repaired = _repaired_observed(run_a)
    repair_failed_schedules = len(EXPECTED_GRID) - repaired["repaired_schedules"]
    k3_triggered = monkeypatch_violations > 0 or repair_failed_schedules > 0

    return {
        "K1": {
            "id": "K1",
            "description": "Kill if either failure class cannot be reproduced against the pinned framework.",
            "observed": {
                "run_scoped_hitl_overrun_schedules": run_hitl_overruns,
                "thread_second_turn_false_denial_schedules": thread_false_denials,
                "reproduced_classes": int(class_a_reproduced) + int(class_b_reproduced),
            },
            "triggered": k1_triggered,
        },
        "K2": {
            "id": "K2",
            "description": (
                "Kill if any apparent overrun is caused by retrying a model request or "
                "replaying a tool action (retried_requests + duplicate_actions > 0)."
            ),
            "observed": {
                "retried_requests": retried_requests,
                "duplicate_actions": duplicate_actions,
                "retried_plus_duplicate": retried_requests + duplicate_actions,
            },
            "triggered": k2_triggered,
        },
        "K3": {
            "id": "K3",
            "description": (
                "Kill if the proposed repair requires monkeypatching LangGraph execution "
                "internals or fails any of the 24 schedules."
            ),
            "observed": {
                "monkeypatch_violations": monkeypatch_violations,
                "repair_failed_schedules": repair_failed_schedules,
                "targets_checked": int(audit.get("targets_checked", 0)),
            },
            "triggered": k3_triggered,
        },
    }


def compute_gate(evidence: dict[str, Any]) -> dict[str, Any]:
    """Compute the gate report from loaded evidence; never uses hardcoded outcomes."""

    run_a = evidence["run_a"]
    run_b = evidence["run_b"]
    native = _native_observed(run_a)
    repaired = _repaired_observed(run_a)
    witness = _witness_observed(run_a)
    repeat_equal = bool(
        evidence.get("run_a_raw") == evidence.get("run_b_raw")
        and canonical_json(run_a) == canonical_json(run_b)
        and run_a == run_b
    )
    kill = _kill_observed(evidence)

    criteria = [
        {
            "id": "C1",
            "description": (
                "Complete all 24 schedules from the three caps, two interruption modes, "
                "two workloads and two native scopes. Independently count actual model "
                "entries from the fake model."
            ),
            "threshold": "schedules == 24, unclassified_runs == 0, counter_trace_mismatches == 0",
            "observed": {
                "schedules": native["schedules"],
                "unclassified_runs": native["unclassified_runs"],
                "counter_trace_mismatches": native["counter_trace_mismatches"],
            },
            "passed": (
                native["schedules"] == 24
                and native["unclassified_runs"] == 0
                and native["counter_trace_mismatches"] == 0
            ),
        },
        {
            "id": "C2",
            "description": (
                "Reproduce a run-scoped budget overrun for all three caps when the first "
                "turn demands cap + 2 calls and approvals interrupt execution."
            ),
            "threshold": "hitl_run_overrun_caps == [1, 2, 3]",
            "observed": {"hitl_run_overrun_caps": native["hitl_run_overrun_caps"]},
            "passed": native["hitl_run_overrun_caps"] == [1, 2, 3],
        },
        {
            "id": "C3",
            "description": (
                "Reproduce thread-level rejection of a one-call second turn following an "
                "exhausted first-turn budget at all three caps. Uninterrupted run-scoped "
                "controls must enforce their caps."
            ),
            "threshold": (
                "thread_false_denial_caps == [1, 2, 3], plain_run_overruns == 0"
            ),
            "observed": {
                "thread_false_denial_caps": native["thread_false_denial_caps"],
                "plain_run_overruns": native["plain_run_overruns"],
            },
            "passed": (
                native["thread_false_denial_caps"] == [1, 2, 3]
                and native["plain_run_overruns"] == 0
            ),
        },
        {
            "id": "C4",
            "description": (
                "The turn-scoped implementation allows exactly min(demand, cap) model "
                "entries on turn one and exactly one on turn two in every schedule."
            ),
            "threshold": (
                "repaired_schedules == 24, repair_excess_calls == 0, "
                "repair_false_denials == 0"
            ),
            "observed": {
                "repaired_schedules": repaired["repaired_schedules"],
                "repair_excess_calls": repaired["repair_excess_calls"],
                "repair_false_denials": repaired["repair_false_denials"],
            },
            "passed": (
                repaired["repaired_schedules"] == 24
                and repaired["repair_excess_calls"] == 0
                and repaired["repair_false_denials"] == 0
            ),
        },
        {
            "id": "C5",
            "description": (
                "Produce at least one minimized, replayable witness for each failure class "
                "and identical reports across two runs."
            ),
            "threshold": (
                "minimal_witness_classes == 2, witness_replay_failures == 0, "
                "repeat_equal == true"
            ),
            "observed": {
                "minimal_witness_classes": witness["minimal_witness_classes"],
                "witness_replay_failures": witness["witness_replay_failures"],
                "repeat_equal": repeat_equal,
            },
            "passed": (
                witness["minimal_witness_classes"] == 2
                and witness["witness_replay_failures"] == 0
                and repeat_equal
            ),
        },
    ]

    kill_criteria = [kill[key] for key in ("K1", "K2", "K3")]
    all_success_passed = all(item["passed"] for item in criteria)
    kill_triggered = any(item["triggered"] for item in kill_criteria)
    return {
        "schema": "turnquota.gate.v1",
        "project": "turnquota",
        "seed": run_a["seed"],
        "pinned_versions": run_a["pinned_versions"],
        "criteria": criteria,
        "kill_criteria": kill_criteria,
        "all_success_passed": all_success_passed,
        "kill_triggered": kill_triggered,
        "gate_passed": all_success_passed and not kill_triggered,
        "evidence_sha256": evidence["evidence_sha256"],
    }
