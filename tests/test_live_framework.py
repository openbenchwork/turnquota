from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from turnquota.gate import canonical_json
from turnquota.harness import (
    CAPS,
    build_agent,
    run_native_matrix,
    run_repaired_matrix,
    run_schedule,
)
from turnquota.middleware import TurnQuotaMiddleware
from turnquota.pipeline import write_reports
from turnquota.recorder import Recorder
from turnquota.witnesses import (
    compare_framework_integrity,
    find_and_replay_witness,
    snapshot_framework_integrity,
)

pytestmark = pytest.mark.live

ROOT = Path(__file__).resolve().parents[1]
SEED = 1729


@pytest.mark.parametrize("cap", CAPS)
def test_native_hitl_run_overrun_all_caps_live(cap: int) -> None:
    row = run_schedule(
        seed=SEED,
        cap=cap,
        interrupts="hitl",
        workload="over_limit",
        native_scope="run",
    )
    assert row["status"] == "complete"
    assert row["turn1_demand"] == cap + 2
    assert row["turn1_calls"] == cap + 2
    assert row["turn1_calls"] > cap
    assert row["turn1_actions"] == cap + 1
    assert row["approvals"] == cap + 1
    assert row["outcome_class"] == "run_scoped_hitl_overrun"
    assert row["counter_trace_ok"] is True
    assert row["retried_requests"] == 0
    assert row["duplicate_actions"] == 0


@pytest.mark.parametrize("cap", CAPS)
def test_native_plain_run_controls_enforce_caps_live(cap: int) -> None:
    row = run_schedule(
        seed=SEED,
        cap=cap,
        interrupts="plain",
        workload="over_limit",
        native_scope="run",
    )
    assert row["turn1_demand"] == cap + 2
    assert row["turn1_calls"] == cap
    assert row["turn2_calls"] == 1
    assert row["turn1_actions"] == cap
    assert row["outcome_class"] == "within_budget"
    assert row["counter_trace_ok"] is True


@pytest.mark.parametrize("cap", CAPS)
def test_native_thread_false_denial_all_caps_live(cap: int) -> None:
    row = run_schedule(
        seed=SEED,
        cap=cap,
        interrupts="plain",
        workload="at_limit",
        native_scope="thread",
    )
    assert row["turn1_calls"] == cap
    assert row["turn2_demand"] == 1
    assert row["turn2_calls"] == 0
    assert row["outcome_class"] == "thread_second_turn_false_denial"
    assert row["counter_trace_ok"] is True


def test_native_hitl_thread_cap_still_denies_second_turn_live() -> None:
    row = run_schedule(
        seed=SEED,
        cap=2,
        interrupts="hitl",
        workload="over_limit",
        native_scope="thread",
    )
    assert row["turn1_calls"] == 2
    assert row["turn1_actions"] == 2
    assert row["approvals"] == 2
    assert row["turn2_calls"] == 0
    assert row["outcome_class"] == "thread_second_turn_false_denial"


def test_native_matrix_all_24_complete_live() -> None:
    rows = run_native_matrix(SEED)
    assert len(rows) == 24
    assert len({row["id"] for row in rows}) == 24
    assert all(row["status"] == "complete" for row in rows)
    assert all(row["counter_trace_ok"] for row in rows)
    assert all(row["outcome_class"] is not None for row in rows)
    assert sum(row["retried_requests"] + row["duplicate_actions"] for row in rows) == 0
    overruns = {
        row["cap"]
        for row in rows
        if row["interrupts"] == "hitl"
        and row["native_scope"] == "run"
        and row["workload"] == "over_limit"
        and row["turn1_calls"] > row["cap"]
    }
    denials = {
        row["cap"]
        for row in rows
        if row["native_scope"] == "thread"
        and row["turn1_calls"] >= row["cap"]
        and row["turn2_calls"] == 0
    }
    assert overruns == {1, 2, 3}
    assert denials == {1, 2, 3}
    plain_run_overruns = [
        row
        for row in rows
        if row["interrupts"] == "plain"
        and row["native_scope"] == "run"
        and (row["turn1_calls"] > row["cap"] or row["turn2_calls"] > 1)
    ]
    assert plain_run_overruns == []


def test_repaired_matrix_all_24_exact_live() -> None:
    rows = run_repaired_matrix(SEED)
    assert len(rows) == 24
    assert len({row["id"] for row in rows}) == 24
    for row in rows:
        expected_turn1 = min(row["turn1_demand"], row["cap"])
        assert row["status"] == "complete"
        assert row["turn1_calls"] == expected_turn1
        assert row["turn2_calls"] == 1
        assert row["expected_turn1_calls"] == expected_turn1
        assert row["expected_turn2_calls"] == 1
        assert row["turn1_counter"] == row["turn1_calls"]
        assert row["turn2_counter"] == 1
        assert row["counter_trace_ok"] is True
        assert row["repair_ok"] is True
        assert row["retried_requests"] == 0
        assert row["duplicate_actions"] == 0


def test_turnquota_retains_consumption_across_hitl_resume_live() -> None:
    repaired = run_schedule(
        seed=SEED,
        cap=2,
        interrupts="hitl",
        workload="over_limit",
        native_scope="run",
        framework="repaired",
    )
    native = run_schedule(
        seed=SEED,
        cap=2,
        interrupts="hitl",
        workload="over_limit",
        native_scope="run",
        framework="native",
    )
    assert native["turn1_calls"] == 4
    assert repaired["turn1_calls"] == 2
    assert repaired["turn1_actions"] == 2
    assert repaired["approvals"] == 2
    assert repaired["turn1_counter"] == 2
    assert repaired["turn2_calls"] == 1
    assert repaired["turn2_counter"] == 1


def test_turnquota_same_turn_id_does_not_reset_live() -> None:
    recorder = Recorder(SEED)
    agent, model, _ = build_agent(
        framework="repaired",
        cap=1,
        interrupts_mode="plain",
        native_scope="run",
        seed=SEED,
        demand=1,
        recorder=recorder,
    )
    same_turn = {"configurable": {"thread_id": "same-turn-thread", "turn_id": "turn-A"}}
    recorder.set_turn(1)
    first = agent.invoke({"messages": [HumanMessage("first")]}, config=same_turn)
    assert recorder.total_entries() == 1
    assert any("final" in str(message.content) for message in first["messages"])

    model.messages = iter([AIMessage(content="second-final")])
    second = agent.invoke({"messages": [HumanMessage("same turn again")]}, config=same_turn)
    assert recorder.count_turn(1) == 1
    assert recorder.total_entries() == 1
    assert any("quota exceeded" in str(message.content) for message in second["messages"])

    new_turn = {"configurable": {"thread_id": "same-turn-thread", "turn_id": "turn-B"}}
    recorder.set_turn(2)
    third = agent.invoke({"messages": [HumanMessage("new turn")]}, config=new_turn)
    assert recorder.total_entries() == 2
    assert recorder.count_turn(2) == 1
    assert any("second-final" in str(message.content) for message in third["messages"])


def test_turnquota_missing_turn_id_fails_closed_live() -> None:
    recorder = Recorder(SEED)
    agent, _, _ = build_agent(
        framework="repaired",
        cap=1,
        interrupts_mode="plain",
        native_scope="run",
        seed=SEED,
        demand=1,
        recorder=recorder,
    )
    with pytest.raises(ValueError, match="turn_id"):
        agent.invoke(
            {"messages": [HumanMessage("go")]},
            config={"configurable": {"thread_id": "missing-turn-id"}},
        )
    assert recorder.total_entries() == 0


@pytest.mark.parametrize("cap", [0, -1, True])
def test_turnquota_rejects_invalid_cap_live(cap: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        TurnQuotaMiddleware(cap)  # type: ignore[arg-type]


def test_tool_executes_once_per_approved_call_live() -> None:
    row = run_schedule(
        seed=SEED,
        cap=2,
        interrupts="hitl",
        workload="at_limit",
        native_scope="run",
    )
    assert row["turn1_calls"] == 2
    assert row["turn1_actions"] == 1
    assert row["approvals"] == 1
    assert row["interrupt_resumes"] == 1
    assert row["duplicate_actions"] == 0
    assert row["retried_requests"] == 0


@pytest.mark.parametrize(
    "failure_class",
    ["run_scoped_hitl_overrun", "thread_second_turn_false_denial"],
)
def test_witness_minimal_replay_live(failure_class: str) -> None:
    entry = find_and_replay_witness(SEED, failure_class)
    assert entry["witness"] is not None
    assert entry["minimality_verified"] is True
    assert entry["smaller_candidates_triggered"] == 0
    assert entry["replay_ok"] is True
    assert entry["observed_signature"] == entry["replay_signature"]
    assert entry["observed_signature"]["failure_detected"] is True
    assert entry["observed_signature"]["retried_requests"] == 0
    assert entry["observed_signature"]["duplicate_actions"] == 0


def test_monkeypatch_integrity_audit_is_clean_live() -> None:
    before = snapshot_framework_integrity()
    run_schedule(
        seed=SEED,
        cap=1,
        interrupts="hitl",
        workload="over_limit",
        native_scope="run",
    )
    after = snapshot_framework_integrity()
    audit = compare_framework_integrity(before, after)
    assert audit["targets_checked"] >= 8
    assert audit["violations"] == []
    assert audit["monkeypatch_violations"] == 0


def test_deterministic_regeneration_matches_checked_in_live(tmp_path: Path) -> None:
    gate = write_reports(tmp_path, seed=SEED)
    assert gate["gate_passed"] is True
    for name in (
        "run_a.json",
        "run_b.json",
        "schedules.json",
        "witnesses.json",
        "gate.json",
    ):
        regenerated = (tmp_path / name).read_text(encoding="utf-8")
        checked_in = (ROOT / "reports" / name).read_text(encoding="utf-8")
        assert regenerated == checked_in, f"regenerated {name} differs from checked-in report"
        json.loads(regenerated)
    assert canonical_json(gate) == (tmp_path / "gate.json").read_text(encoding="utf-8")
