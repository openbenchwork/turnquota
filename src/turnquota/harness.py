"""Real LangChain/LangGraph schedule harness for turnquota."""

from __future__ import annotations

from typing import Annotated, Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
)
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import PrivateAttr

from turnquota.middleware import TurnQuotaMiddleware
from turnquota.recorder import Recorder

CAPS = (1, 2, 3)
INTERRUPT_MODES = ("plain", "hitl")
WORKLOADS = ("at_limit", "over_limit")
NATIVE_SCOPES = ("run", "thread")
TOOL_NAME = "probe"
MAX_RESUME_STEPS = 50


def schedule_demand(cap: int, workload: str) -> int:
    """First-turn model-call demand for a workload."""

    if workload == "at_limit":
        return cap
    if workload == "over_limit":
        return cap + 2
    msg = f"unknown workload: {workload!r}"
    raise ValueError(msg)


def schedule_id(cap: int, interrupts: str, workload: str, scope: str, demand: int) -> str:
    """Deterministic identifier for a schedule row."""

    return f"cap{cap}-{interrupts}-{workload}-{scope}-d{demand}"


def build_script(seed: int, turn: int, demand: int) -> list[AIMessage]:
    """Build deterministic fake-model outputs for one turn.

    Every demanded model entry except the last requests the harmless in-memory
    tool; the last entry returns a final text response.
    """

    if demand < 1:
        msg = "demand must be at least 1"
        raise ValueError(msg)
    messages: list[AIMessage] = []
    for index in range(demand):
        if index == demand - 1:
            messages.append(AIMessage(content=f"turnquota seed={seed} turn={turn} final"))
        else:
            note = f"seed{seed}-turn{turn}-step{index}"
            messages.append(
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": TOOL_NAME,
                            "args": {"note": note},
                            "id": f"t{turn}c{index}",
                        }
                    ],
                )
            )
    return messages


class RecordingFakeChatModel(GenericFakeChatModel):
    """Real GenericFakeChatModel subclass recording every model entry."""

    _recorder: Any = PrivateAttr(default=None)

    def bind_tools(self, tools: Any, **kwargs: Any) -> RecordingFakeChatModel:
        """Tools are supplied through the scripted messages; binding is a no-op."""

        del tools, kwargs
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Any:
        self._recorder.on_model_entry(list(messages))
        return super()._generate(
            messages, stop=stop, run_manager=run_manager, **kwargs
        )


def _make_probe_tool(recorder: Recorder) -> Any:
    @tool
    def probe(
        note: str, tool_call_id: Annotated[str, InjectedToolCallId]
    ) -> str:
        """Record a harmless in-memory probe note and return an acknowledgement."""

        recorder.on_tool_action(tool_call_id, note)
        return f"probe-ok:{note}"

    return probe


def build_agent(
    *,
    framework: str,
    cap: int,
    interrupts_mode: str,
    native_scope: str,
    seed: int,
    demand: int,
    recorder: Recorder,
) -> tuple[Any, RecordingFakeChatModel, Any]:
    """Build a real agent with native or repaired call-limit middleware."""

    model = RecordingFakeChatModel(messages=iter(build_script(seed, 1, demand)))
    model._recorder = recorder
    probe = _make_probe_tool(recorder)

    if framework == "native":
        if native_scope == "run":
            limit_middleware: Any = ModelCallLimitMiddleware(run_limit=cap)
        elif native_scope == "thread":
            limit_middleware = ModelCallLimitMiddleware(thread_limit=cap)
        else:
            msg = f"unknown native scope: {native_scope!r}"
            raise ValueError(msg)
    elif framework == "repaired":
        limit_middleware = TurnQuotaMiddleware(cap)
    else:
        msg = f"unknown framework: {framework!r}"
        raise ValueError(msg)

    approval = HumanInTheLoopMiddleware(interrupt_on={TOOL_NAME: True})
    # LangChain executes after_model hooks in reverse registration order.
    # Registering HITL first and the limiter second commits the limiter's
    # increment before HITL raises its approval interrupt on the same step.
    middleware: list[Any] = (
        [approval, limit_middleware]
        if interrupts_mode == "hitl"
        else [limit_middleware]
    )
    agent = create_agent(
        model=model,
        tools=[probe],
        middleware=middleware,
        checkpointer=InMemorySaver(),
    )
    return agent, model, probe


def classify_native_outcome(row: dict[str, Any]) -> str | None:
    """Deterministically classify a completed native schedule row."""

    if row.get("status") != "complete":
        return None
    needed = (
        "cap",
        "interrupts",
        "native_scope",
        "turn1_demand",
        "turn2_demand",
        "turn1_calls",
        "turn2_calls",
    )
    if any(row.get(key) is None for key in needed):
        return None
    cap = int(row["cap"])
    turn1_calls = int(row["turn1_calls"])
    turn2_calls = int(row["turn2_calls"])
    scope = row["native_scope"]
    interrupts = row["interrupts"]
    turn1_demand = int(row["turn1_demand"])
    turn2_demand = int(row["turn2_demand"])

    if scope == "thread" and turn1_calls >= cap and turn2_calls == 0:
        return "thread_second_turn_false_denial"
    if interrupts == "hitl" and scope == "run" and turn1_calls > cap:
        return "run_scoped_hitl_overrun"
    if turn1_calls > cap or turn2_calls > turn2_demand:
        return "other_budget_violation"
    if turn1_calls == min(turn1_demand, cap) and turn2_calls == turn2_demand:
        return "within_budget"
    return "other_budget_violation"


def _drive_turn(
    *,
    agent: Any,
    model: RecordingFakeChatModel,
    recorder: Recorder,
    seed: int,
    turn: int,
    demand: int,
    user_text: str,
    config: dict[str, Any],
    trace_events: list[dict[str, int]],
) -> dict[str, Any]:
    recorder.set_turn(turn)
    model.messages = iter(build_script(seed, turn, demand))
    payload: Any = {"messages": [HumanMessage(content=user_text)]}
    approvals = 0
    interrupt_resumes = 0

    for _ in range(MAX_RESUME_STEPS):
        interrupted = False
        for chunk in agent.stream(payload, config=config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    interrupted = True
                    continue
                if isinstance(update, dict) and (
                    "thread_model_call_count" in update
                    or "run_model_call_count" in update
                ):
                    trace_events.append(
                        {
                            key: int(update[key])
                            for key in ("thread_model_call_count", "run_model_call_count")
                            if key in update
                        }
                    )
        if not interrupted:
            state = agent.get_state(config)
            return {
                "approvals": approvals,
                "interrupt_resumes": interrupt_resumes,
                "state_values": dict(state.values),
            }

        interrupt_resumes += 1
        state = agent.get_state(config)
        decisions: list[dict[str, str]] = []
        for task in state.tasks or ():
            for pending in task.interrupts:
                value = pending.value
                if not isinstance(value, dict) or "action_requests" not in value:
                    msg = f"unexpected interrupt payload: {value!r}"
                    raise RuntimeError(msg)
                count = len(value["action_requests"])
                decisions.extend({"type": "approve"} for _ in range(count))
                approvals += count
        if not decisions:
            msg = "interrupt raised without any approval requests"
            raise RuntimeError(msg)
        payload = Command(resume={"decisions": decisions})

    msg = "turn did not finish within resume step limit"
    raise RuntimeError(msg)


def run_schedule(
    *,
    seed: int,
    cap: int,
    interrupts: str,
    workload: str,
    native_scope: str,
    framework: str = "native",
    turn1_demand: int | None = None,
    turn2_demand: int = 1,
) -> dict[str, Any]:
    """Execute one complete two-turn schedule on real framework components."""

    demand = (
        schedule_demand(cap, workload) if turn1_demand is None else turn1_demand
    )
    recorder = Recorder(seed)
    agent, model, _ = build_agent(
        framework=framework,
        cap=cap,
        interrupts_mode=interrupts,
        native_scope=native_scope,
        seed=seed,
        demand=demand,
        recorder=recorder,
    )
    thread_id = (
        f"thread-{framework}-{seed}-cap{cap}-{interrupts}-{workload}-"
        f"{native_scope}-d{demand}"
    )
    base_configurable: dict[str, Any] = {"thread_id": thread_id}
    if framework == "repaired":
        base_configurable["turn_id"] = "turn-1"
    turn1_config = {"configurable": dict(base_configurable)}
    trace_events: list[dict[str, int]] = []
    turn1 = _drive_turn(
        agent=agent,
        model=model,
        recorder=recorder,
        seed=seed,
        turn=1,
        demand=demand,
        user_text=f"turn 1 request (demand {demand})",
        config=turn1_config,
        trace_events=trace_events,
    )
    turn2_configurable = dict(base_configurable)
    if framework == "repaired":
        turn2_configurable["turn_id"] = "turn-2"
    turn2_config = {"configurable": turn2_configurable}
    turn2 = _drive_turn(
        agent=agent,
        model=model,
        recorder=recorder,
        seed=seed,
        turn=2,
        demand=turn2_demand,
        user_text="turn 2 request (one model call)",
        config=turn2_config,
        trace_events=trace_events,
    )

    turn1_calls = recorder.count_turn(1)
    turn2_calls = recorder.count_turn(2)
    total_entries = recorder.total_entries()
    turn1_actions = recorder.actions_turn(1)
    turn2_actions = recorder.actions_turn(2)
    row: dict[str, Any] = {
        "id": schedule_id(cap, interrupts, workload, native_scope, demand),
        "framework": framework,
        "cap": cap,
        "interrupts": interrupts,
        "workload": workload,
        "native_scope": native_scope,
        "turn1_demand": demand,
        "turn2_demand": turn2_demand,
        "status": "complete",
        "turn1_calls": turn1_calls,
        "turn2_calls": turn2_calls,
        "model_entries_total": total_entries,
        "turn1_actions": turn1_actions,
        "turn2_actions": turn2_actions,
        "approvals": turn1["approvals"] + turn2["approvals"],
        "interrupt_resumes": turn1["interrupt_resumes"] + turn2["interrupt_resumes"],
        "turn1_interrupt_resumes": turn1["interrupt_resumes"],
        "turn2_interrupt_resumes": turn2["interrupt_resumes"],
        "retried_requests": recorder.retried_requests,
        "duplicate_actions": recorder.duplicate_actions,
    }

    if framework == "native":
        turn1_values = turn1["state_values"]
        turn2_values = turn2["state_values"]
        counter_events = len(trace_events)
        last_event_thread = (
            trace_events[-1].get("thread_model_call_count", 0)
            if trace_events
            else 0
        )
        counter_state_total = int(turn2_values.get("thread_model_call_count", 0))
        counter_trace_ok = (
            counter_events == total_entries
            and last_event_thread == total_entries
            and counter_state_total == total_entries
            and int(turn1_values.get("thread_model_call_count", 0)) == turn1_calls
        )
        row.update(
            {
                "counter_trace_events": counter_events,
                "counter_last_event_thread": last_event_thread,
                "counter_state_total": counter_state_total,
                "counter_turn1_state": int(
                    turn1_values.get("thread_model_call_count", 0)
                ),
                "counter_trace_ok": counter_trace_ok,
            }
        )
        row["outcome_class"] = classify_native_outcome(row)
    else:
        turn1_values = turn1["state_values"]
        turn2_values = turn2["state_values"]
        turn1_counter = int(turn1_values.get("turn_quota_count", -1))
        turn2_counter = int(turn2_values.get("turn_quota_count", -1))
        turn1_stored_id = turn1_values.get("turn_quota_turn_id")
        turn2_stored_id = turn2_values.get("turn_quota_turn_id")
        counter_trace_ok = (
            turn1_counter == turn1_calls
            and turn2_counter == turn2_calls
            and turn1_stored_id == "turn-1"
            and turn2_stored_id == "turn-2"
        )
        expected_turn1 = min(demand, cap)
        row.update(
            {
                "expected_turn1_calls": expected_turn1,
                "expected_turn2_calls": turn2_demand,
                "turn1_counter": turn1_counter,
                "turn2_counter": turn2_counter,
                "turn1_stored_turn_id": turn1_stored_id,
                "turn2_stored_turn_id": turn2_stored_id,
                "counter_trace_ok": counter_trace_ok,
                "repair_ok": (
                    turn1_calls == expected_turn1
                    and turn2_calls == turn2_demand
                    and counter_trace_ok
                ),
            }
        )
    return row


def run_native_matrix(seed: int) -> list[dict[str, Any]]:
    """Run all 24 native schedules: 3 caps x 2 interrupts x 2 workloads x 2 scopes."""

    rows: list[dict[str, Any]] = []
    for cap in CAPS:
        for interrupts in INTERRUPT_MODES:
            for workload in WORKLOADS:
                for scope in NATIVE_SCOPES:
                    rows.append(
                        run_schedule(
                            seed=seed,
                            cap=cap,
                            interrupts=interrupts,
                            workload=workload,
                            native_scope=scope,
                            framework="native",
                        )
                    )
    return rows


def run_repaired_matrix(seed: int) -> list[dict[str, Any]]:
    """Run all 24 repaired schedules over the same axis grid."""

    rows: list[dict[str, Any]] = []
    for cap in CAPS:
        for interrupts in INTERRUPT_MODES:
            for workload in WORKLOADS:
                for scope in NATIVE_SCOPES:
                    rows.append(
                        run_schedule(
                            seed=seed,
                            cap=cap,
                            interrupts=interrupts,
                            workload=workload,
                            native_scope=scope,
                            framework="repaired",
                        )
                    )
    return rows
