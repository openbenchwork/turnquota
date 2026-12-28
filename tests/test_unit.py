from __future__ import annotations

import copy
import importlib.metadata
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from turnquota.gate import (
    EvidenceError,
    canonical_json,
    compute_gate,
    load_evidence,
)
from turnquota.harness import (
    CAPS,
    INTERRUPT_MODES,
    NATIVE_SCOPES,
    WORKLOADS,
    classify_native_outcome,
    schedule_demand,
)
from turnquota.recorder import Recorder, messages_signature

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def _evidence() -> dict:
    return load_evidence(REPORTS)


def test_canonical_json_is_key_order_independent() -> None:
    first = canonical_json({"b": 1, "a": {"z": [3, 2, 1], "y": True}})
    second = canonical_json({"a": {"y": True, "z": [3, 2, 1]}, "b": 1})
    assert first == second
    assert first.endswith("\n")


def test_messages_signature_ignores_random_ids_and_detects_tool_args() -> None:
    first = [
        HumanMessage(content="go", id="human-a"),
        AIMessage(
            content="",
            tool_calls=[{"name": "probe", "args": {"note": "x"}, "id": "call-1"}],
            id="ai-a",
        ),
        ToolMessage(content="probe-ok:x", tool_call_id="call-1", name="probe", id="tool-a"),
    ]
    second = [
        HumanMessage(content="go", id="human-b"),
        AIMessage(
            content="",
            tool_calls=[{"name": "probe", "args": {"note": "x"}, "id": "call-1"}],
            id="ai-b",
        ),
        ToolMessage(content="probe-ok:x", tool_call_id="call-1", name="probe", id="tool-b"),
    ]
    changed = copy.deepcopy(second)
    changed[1].tool_calls[0]["args"]["note"] = "y"
    assert messages_signature(first) == messages_signature(second)
    assert messages_signature(first) != messages_signature(changed)


def test_recorder_counts_entries_retries_and_duplicate_actions() -> None:
    recorder = Recorder(seed=1729)
    recorder.set_turn(1)
    messages = [HumanMessage(content="go")]
    recorder.on_model_entry(messages)
    recorder.on_model_entry(messages)
    recorder.on_tool_action("t1c0", "seed1729-turn1-step0")
    recorder.on_tool_action("t1c0", "seed1729-turn1-step0")
    recorder.set_turn(2)
    recorder.on_model_entry([HumanMessage(content="next")])
    assert recorder.count_turn(1) == 2
    assert recorder.count_turn(2) == 1
    assert recorder.total_entries() == 3
    assert recorder.retried_requests == 1
    assert recorder.total_actions() == 2
    assert recorder.duplicate_actions == 1


def test_schedule_grid_axes_and_demands() -> None:
    grid = {
        (cap, interrupts, workload, scope)
        for cap in CAPS
        for interrupts in INTERRUPT_MODES
        for workload in WORKLOADS
        for scope in NATIVE_SCOPES
    }
    assert len(grid) == 24
    assert [schedule_demand(cap, "at_limit") for cap in CAPS] == [1, 2, 3]
    assert [schedule_demand(cap, "over_limit") for cap in CAPS] == [3, 4, 5]


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (
            {
                "status": "complete",
                "cap": 2,
                "interrupts": "plain",
                "native_scope": "run",
                "turn1_demand": 4,
                "turn2_demand": 1,
                "turn1_calls": 2,
                "turn2_calls": 1,
            },
            "within_budget",
        ),
        (
            {
                "status": "complete",
                "cap": 3,
                "interrupts": "hitl",
                "native_scope": "run",
                "turn1_demand": 5,
                "turn2_demand": 1,
                "turn1_calls": 5,
                "turn2_calls": 1,
            },
            "run_scoped_hitl_overrun",
        ),
        (
            {
                "status": "complete",
                "cap": 1,
                "interrupts": "hitl",
                "native_scope": "thread",
                "turn1_demand": 3,
                "turn2_demand": 1,
                "turn1_calls": 1,
                "turn2_calls": 0,
            },
            "thread_second_turn_false_denial",
        ),
        (
            {
                "status": "complete",
                "cap": 2,
                "interrupts": "plain",
                "native_scope": "run",
                "turn1_demand": 2,
                "turn2_demand": 1,
                "turn1_calls": 2,
                "turn2_calls": 2,
            },
            "other_budget_violation",
        ),
        ({"status": "incomplete"}, None),
    ],
)
def test_classify_native_outcome_cases(row: dict, expected: str | None) -> None:
    assert classify_native_outcome(row) == expected


def test_installed_framework_versions_match_pre_registered_pins() -> None:
    assert importlib.metadata.version("langchain") == "1.7.0"
    assert importlib.metadata.version("langchain-core") == "1.9.5"
    assert importlib.metadata.version("langgraph") == "1.3.3"


def test_checked_in_evidence_counts_and_gate_are_consistent() -> None:
    evidence = _evidence()
    gate = compute_gate(evidence)
    on_disk = (REPORTS / "gate.json").read_text(encoding="utf-8")
    assert on_disk == canonical_json(gate)
    assert gate["gate_passed"] is True
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is False
    assert all(item["passed"] for item in gate["criteria"])
    assert not any(item["triggered"] for item in gate["kill_criteria"])

    artifact = evidence["run_a"]
    native_rows = artifact["native_schedules"]
    repaired_rows = artifact["repaired_schedules"]
    assert len(native_rows) == 24
    assert len(repaired_rows) == 24
    assert all(row["status"] == "complete" for row in native_rows)
    assert all(row["repair_ok"] for row in repaired_rows)
    classes = [row["outcome_class"] for row in native_rows]
    assert classes.count("within_budget") == 9
    assert classes.count("run_scoped_hitl_overrun") == 3
    assert classes.count("thread_second_turn_false_denial") == 12


def test_gate_repeat_mismatch_fails_c5() -> None:
    evidence = _evidence()
    evidence["run_b"] = copy.deepcopy(evidence["run_b"])
    evidence["run_b"]["seed"] = 1730
    gate = compute_gate(evidence)
    c5 = next(item for item in gate["criteria"] if item["id"] == "C5")
    assert c5["observed"]["repeat_equal"] is False
    assert c5["passed"] is False
    assert gate["gate_passed"] is False


@pytest.mark.parametrize("field", ["retried_requests", "duplicate_actions"])
def test_gate_retry_or_duplicate_triggers_kill_k2(field: str) -> None:
    evidence = _evidence()
    evidence["run_a"] = copy.deepcopy(evidence["run_a"])
    evidence["run_a"]["native_schedules"][0][field] = 1
    gate = compute_gate(evidence)
    k2 = next(item for item in gate["kill_criteria"] if item["id"] == "K2")
    assert k2["triggered"] is True
    assert k2["observed"]["retried_plus_duplicate"] >= 1
    assert gate["gate_passed"] is False


def test_gate_monkeypatch_violation_triggers_kill_k3() -> None:
    evidence = _evidence()
    evidence["run_a"] = copy.deepcopy(evidence["run_a"])
    evidence["run_a"]["monkeypatch_audit"]["violations"] = ["Pregel.stream"]
    evidence["run_a"]["monkeypatch_audit"]["monkeypatch_violations"] = 1
    gate = compute_gate(evidence)
    k3 = next(item for item in gate["kill_criteria"] if item["id"] == "K3")
    assert k3["triggered"] is True
    assert k3["observed"]["monkeypatch_violations"] == 1
    assert gate["gate_passed"] is False


def test_gate_repair_failure_fails_c4_and_triggers_k3() -> None:
    evidence = _evidence()
    evidence["run_a"] = copy.deepcopy(evidence["run_a"])
    row = evidence["run_a"]["repaired_schedules"][0]
    row["turn1_calls"] = row["expected_turn1_calls"] + 1
    row["repair_ok"] = False
    gate = compute_gate(evidence)
    c4 = next(item for item in gate["criteria"] if item["id"] == "C4")
    k3 = next(item for item in gate["kill_criteria"] if item["id"] == "K3")
    assert c4["observed"]["repaired_schedules"] == 23
    assert c4["observed"]["repair_excess_calls"] >= 1
    assert c4["passed"] is False
    assert k3["observed"]["repair_failed_schedules"] == 1
    assert k3["triggered"] is True
    assert gate["gate_passed"] is False


def test_gate_missing_overrun_cap_fails_c2_without_weakening() -> None:
    evidence = _evidence()
    evidence["run_a"] = copy.deepcopy(evidence["run_a"])
    for row in evidence["run_a"]["native_schedules"]:
        if (
            row["interrupts"] == "hitl"
            and row["native_scope"] == "run"
            and row["workload"] == "over_limit"
            and row["cap"] == 3
        ):
            row["turn1_calls"] = 3
            row["outcome_class"] = classify_native_outcome(row)
    gate = compute_gate(evidence)
    c2 = next(item for item in gate["criteria"] if item["id"] == "C2")
    assert c2["observed"]["hitl_run_overrun_caps"] == [1, 2]
    assert c2["passed"] is False
    assert gate["gate_passed"] is False


def test_gate_missing_failure_class_triggers_k1() -> None:
    evidence = _evidence()
    evidence["run_a"] = copy.deepcopy(evidence["run_a"])
    for row in evidence["run_a"]["native_schedules"]:
        if row["native_scope"] == "thread":
            row["turn2_calls"] = 1
            row["outcome_class"] = classify_native_outcome(row)
    gate = compute_gate(evidence)
    k1 = next(item for item in gate["kill_criteria"] if item["id"] == "K1")
    assert k1["observed"]["thread_second_turn_false_denial_schedules"] == 0
    assert k1["triggered"] is True
    assert gate["gate_passed"] is False


def test_gate_tampered_outcome_class_is_unclassified() -> None:
    evidence = _evidence()
    evidence["run_a"] = copy.deepcopy(evidence["run_a"])
    evidence["run_a"]["native_schedules"][0]["outcome_class"] = "bogus"
    gate = compute_gate(evidence)
    c1 = next(item for item in gate["criteria"] if item["id"] == "C1")
    assert c1["observed"]["unclassified_runs"] == 1
    assert c1["passed"] is False


def test_gate_tampered_counter_trace_is_detected() -> None:
    evidence = _evidence()
    evidence["run_a"] = copy.deepcopy(evidence["run_a"])
    evidence["run_a"]["native_schedules"][0]["counter_state_total"] = 999
    gate = compute_gate(evidence)
    c1 = next(item for item in gate["criteria"] if item["id"] == "C1")
    assert c1["observed"]["counter_trace_mismatches"] == 1
    assert c1["passed"] is False


def test_witness_evidence_is_minimal_and_replayable() -> None:
    artifact = _evidence()["run_a"]
    classes = {entry["failure_class"]: entry for entry in artifact["witnesses"]["classes"]}
    run_class = classes["run_scoped_hitl_overrun"]
    thread_class = classes["thread_second_turn_false_denial"]
    for entry in (run_class, thread_class):
        assert entry["minimality_verified"] is True
        assert entry["smaller_candidates_triggered"] == 0
        assert entry["replay_ok"] is True
        assert entry["observed_signature"] == entry["replay_signature"]
        assert entry["observed_signature"]["failure_detected"] is True
        assert entry["witness"]["cap"] == 1
    assert run_class["witness"]["turn1_demand"] == 2
    assert run_class["witness"]["interrupts"] == "hitl"
    assert run_class["witness"]["native_scope"] == "run"
    assert run_class["smaller_candidates_tested"] == 1
    assert run_class["observed_signature"]["turn1_calls"] == 2
    assert run_class["observed_signature"]["approvals"] == 1
    assert thread_class["witness"]["turn1_demand"] == 1
    assert thread_class["witness"]["interrupts"] == "plain"
    assert thread_class["witness"]["native_scope"] == "thread"
    assert thread_class["smaller_candidates_tested"] == 0
    assert thread_class["observed_signature"]["turn2_calls"] == 0


def test_load_evidence_rejects_stale_views(tmp_path: Path) -> None:
    for name in ("run_a.json", "run_b.json", "schedules.json", "witnesses.json", "gate.json"):
        shutil.copy2(REPORTS / name, tmp_path / name)
    schedules = json.loads((tmp_path / "schedules.json").read_text(encoding="utf-8"))
    schedules["native_schedules"][0]["turn1_calls"] += 1
    (tmp_path / "schedules.json").write_text(canonical_json(schedules), encoding="utf-8")
    with pytest.raises(EvidenceError, match="schedules.json is stale"):
        load_evidence(tmp_path)


def test_load_evidence_rejects_missing_file(tmp_path: Path) -> None:
    shutil.copy2(REPORTS / "run_a.json", tmp_path / "run_a.json")
    with pytest.raises(EvidenceError, match="missing evidence file"):
        load_evidence(tmp_path)


def test_check_gate_cli_rejects_stale_gate_report(tmp_path: Path) -> None:
    for name in ("run_a.json", "run_b.json", "schedules.json", "witnesses.json", "gate.json"):
        shutil.copy2(REPORTS / name, tmp_path / name)
    gate_path = tmp_path / "gate.json"
    gate_obj = json.loads(gate_path.read_text(encoding="utf-8"))
    gate_obj["gate_passed"] = True
    gate_obj["criteria"][0]["observed"]["schedules"] = 999
    gate_path.write_text(canonical_json(gate_obj), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "experiments" / "check_gate.py"),
            "--reports-dir",
            str(tmp_path),
            "--check",
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert proc.returncode == 2
    assert "stale or tampered" in proc.stderr
