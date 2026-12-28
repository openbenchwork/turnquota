"""Minimized, replayable witnesses for the two budget failure classes."""

from __future__ import annotations

import hashlib
import inspect
from typing import Any

from turnquota.harness import CAPS, run_schedule


def _demand_label(cap: int, demand: int) -> str:
    if demand == cap:
        return "at_limit"
    if demand > cap:
        return "over_limit"
    return "under_limit"


def _witness_condition(failure_class: str, row: dict[str, Any]) -> bool:
    if failure_class == "run_scoped_hitl_overrun":
        return bool(
            row["framework"] == "native"
            and row["native_scope"] == "run"
            and row["interrupts"] == "hitl"
            and row["turn1_calls"] > row["cap"]
        )
    if failure_class == "thread_second_turn_false_denial":
        return bool(
            row["framework"] == "native"
            and row["native_scope"] == "thread"
            and row["turn1_calls"] >= row["cap"]
            and row["turn2_calls"] == 0
        )
    msg = f"unknown failure class: {failure_class!r}"
    raise ValueError(msg)


def _candidate_space(failure_class: str) -> list[dict[str, Any]]:
    """Deterministic, ordered candidate schedules (smallest parameters first)."""

    candidates: list[dict[str, Any]] = []
    if failure_class == "run_scoped_hitl_overrun":
        for cap in CAPS:
            for demand in range(1, cap + 3):
                candidates.append(
                    {
                        "cap": cap,
                        "interrupts": "hitl",
                        "native_scope": "run",
                        "turn1_demand": demand,
                        "turn2_demand": 1,
                    }
                )
    elif failure_class == "thread_second_turn_false_denial":
        for cap in CAPS:
            for demand in range(1, cap + 3):
                for interrupts in ("plain", "hitl"):
                    candidates.append(
                        {
                            "cap": cap,
                            "interrupts": interrupts,
                            "native_scope": "thread",
                            "turn1_demand": demand,
                            "turn2_demand": 1,
                        }
                    )
    else:
        msg = f"unknown failure class: {failure_class!r}"
        raise ValueError(msg)
    return candidates


def _run_candidate(seed: int, candidate: dict[str, Any]) -> dict[str, Any]:
    return run_schedule(
        seed=seed,
        cap=candidate["cap"],
        interrupts=candidate["interrupts"],
        workload=_demand_label(candidate["cap"], candidate["turn1_demand"]),
        native_scope=candidate["native_scope"],
        framework="native",
        turn1_demand=candidate["turn1_demand"],
        turn2_demand=candidate["turn2_demand"],
    )


def _search_run_summary(candidate: dict[str, Any], row: dict[str, Any], triggered: bool) -> dict[str, Any]:
    return {
        "cap": candidate["cap"],
        "interrupts": candidate["interrupts"],
        "native_scope": candidate["native_scope"],
        "turn1_demand": candidate["turn1_demand"],
        "turn2_demand": candidate["turn2_demand"],
        "turn1_calls": row["turn1_calls"],
        "turn2_calls": row["turn2_calls"],
        "turn1_actions": row["turn1_actions"],
        "turn2_actions": row["turn2_actions"],
        "approvals": row["approvals"],
        "retried_requests": row["retried_requests"],
        "duplicate_actions": row["duplicate_actions"],
        "triggered": triggered,
    }


def _signature(failure_class: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "cap": row["cap"],
        "interrupts": row["interrupts"],
        "native_scope": row["native_scope"],
        "turn1_demand": row["turn1_demand"],
        "turn2_demand": row["turn2_demand"],
        "turn1_calls": row["turn1_calls"],
        "turn2_calls": row["turn2_calls"],
        "turn1_actions": row["turn1_actions"],
        "turn2_actions": row["turn2_actions"],
        "approvals": row["approvals"],
        "interrupt_resumes": row["interrupt_resumes"],
        "retried_requests": row["retried_requests"],
        "duplicate_actions": row["duplicate_actions"],
        "failure_class": failure_class,
        "failure_detected": _witness_condition(failure_class, row),
    }


def find_and_replay_witness(seed: int, failure_class: str) -> dict[str, Any]:
    """Find the first failing candidate, verify minimality, then replay it fresh."""

    search_runs: list[dict[str, Any]] = []
    witness_candidate: dict[str, Any] | None = None
    witness_row: dict[str, Any] | None = None

    for candidate in _candidate_space(failure_class):
        row = _run_candidate(seed, candidate)
        triggered = _witness_condition(failure_class, row)
        search_runs.append(_search_run_summary(candidate, row, triggered))
        if triggered:
            witness_candidate = candidate
            witness_row = row
            break

    if witness_candidate is None or witness_row is None:
        return {
            "failure_class": failure_class,
            "witness": None,
            "search_runs": search_runs,
            "smaller_candidates_tested": len(search_runs),
            "smaller_candidates_triggered": 0,
            "minimality_verified": False,
            "observed_signature": None,
            "replay_signature": None,
            "replay_ok": False,
        }

    # Every candidate before the chosen one is lexicographically smaller in the
    # declared search order and was tested against the real framework.
    smaller = search_runs[:-1]
    smaller_triggered = sum(1 for entry in smaller if entry["triggered"])
    minimality_verified = smaller_triggered == 0

    observed = _signature(failure_class, witness_row)
    replay_row = _run_candidate(seed, witness_candidate)
    replay = _signature(failure_class, replay_row)
    replay_ok = observed == replay and observed["failure_detected"]

    return {
        "failure_class": failure_class,
        "witness": {
            "cap": witness_candidate["cap"],
            "interrupts": witness_candidate["interrupts"],
            "native_scope": witness_candidate["native_scope"],
            "turn1_demand": witness_candidate["turn1_demand"],
            "turn2_demand": witness_candidate["turn2_demand"],
            "demand_shrunk": witness_candidate["turn1_demand"] < witness_candidate["cap"] + 2
            if failure_class == "run_scoped_hitl_overrun"
            else False,
        },
        "search_runs": search_runs,
        "smaller_candidates_tested": len(smaller),
        "smaller_candidates_triggered": smaller_triggered,
        "minimality_verified": minimality_verified,
        "observed_signature": observed,
        "replay_signature": replay,
        "replay_ok": replay_ok,
    }


def run_witnesses(seed: int) -> dict[str, Any]:
    """Generate witnesses for both failure classes."""

    classes = [
        find_and_replay_witness(seed, "run_scoped_hitl_overrun"),
        find_and_replay_witness(seed, "thread_second_turn_false_denial"),
    ]
    return {
        "classes": classes,
        "candidate_runs_total": sum(len(entry["search_runs"]) for entry in classes),
    }


def _callable_fingerprint(obj: Any) -> str:
    source = inspect.getsource(obj)
    metadata = f"{obj.__module__}.{obj.__qualname__}\n{source}"
    return hashlib.sha256(metadata.encode("utf-8")).hexdigest()


def _integrity_targets() -> dict[str, Any]:
    from langchain.agents import create_agent
    from langchain.agents.middleware.human_in_the_loop import (
        HumanInTheLoopMiddleware,
    )
    from langchain.agents.middleware.model_call_limit import (
        ModelCallLimitMiddleware,
    )
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.tools.base import BaseTool
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph.state import CompiledStateGraph
    from langgraph.pregel import Pregel

    return {
        "create_agent": create_agent,
        "ModelCallLimitMiddleware.before_model": ModelCallLimitMiddleware.before_model,
        "ModelCallLimitMiddleware.after_model": ModelCallLimitMiddleware.after_model,
        "HumanInTheLoopMiddleware.after_model": HumanInTheLoopMiddleware.after_model,
        "HumanInTheLoopMiddleware.wrap_tool_call": HumanInTheLoopMiddleware.wrap_tool_call,
        "BaseChatModel.invoke": BaseChatModel.invoke,
        "BaseTool.invoke": BaseTool.invoke,
        "InMemorySaver.get_tuple": InMemorySaver.get_tuple,
        "CompiledStateGraph.invoke": CompiledStateGraph.invoke,
        "Pregel.stream": Pregel.stream,
    }


def snapshot_framework_integrity() -> dict[str, str]:
    """Fingerprint real framework entry points to detect monkeypatching."""

    targets = _integrity_targets()
    return {name: _callable_fingerprint(obj) for name, obj in sorted(targets.items())}


def compare_framework_integrity(
    before: dict[str, str], after: dict[str, str]
) -> dict[str, Any]:
    violations = sorted(
        name
        for name in set(before) | set(after)
        if before.get(name) != after.get(name)
    )
    return {
        "targets_checked": len(before),
        "violations": violations,
        "monkeypatch_violations": len(violations),
    }
