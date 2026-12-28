# Findings — turnquota v0.1.0

Seed `1729`, pinned `langchain==1.7.0`, `langchain-core==1.9.5`, `langgraph==1.3.3`.
All numbers below come from the checked-in evidence in this directory:
`run_a.json` and `run_b.json` (byte-identical canonical reports), `schedules.json`,
`witnesses.json`, and `gate.json`. The full experiment was executed twice independently
(53 real schedule executions per artifact; 106 total across both runs).

## Gate result

`gate_passed = true`, `all_success_passed = true`, `kill_triggered = false`.

| # | Criterion | Threshold | Observed | Passed |
|---|---|---|---|---|
| C1 | Complete all 24 schedules; independent model entry count; classification and trace agreement | `schedules == 24`, `unclassified_runs == 0`, `counter_trace_mismatches == 0` | 24, 0, 0 | true |
| C2 | Run-scoped HITL overrun at all caps for first-turn demand `cap + 2` | `hitl_run_overrun_caps == [1,2,3]` | `[1, 2, 3]` | true |
| C3 | Thread-level false denial of one-call second turn at all caps; plain run controls enforce caps | `thread_false_denial_caps == [1,2,3]`, `plain_run_overruns == 0` | `[1, 2, 3]`, 0 | true |
| C4 | Turn-scoped repair allows `min(demand, cap)` on turn one and exactly one on turn two in all 24 schedules | `repaired_schedules == 24`, `repair_excess_calls == 0`, `repair_false_denials == 0` | 24, 0, 0 | true |
| C5 | Minimal replayable witness per failure class and identical reports across two runs | `minimal_witness_classes == 2`, `witness_replay_failures == 0`, `repeat_equal == true` | 2, 0, true | true |

| Kill criterion | Observed | Triggered |
|---|---|---|
| K1 Either failure class cannot be reproduced | 2/2 classes reproduced: 3 run-scoped HITL overrun schedules, 12 thread false-denial schedules | false |
| K2 Retried model request or replayed tool action | `retried_requests = 0`, `duplicate_actions = 0`, sum 0 | false |
| K3 Monkeypatching internals or repair fails any schedule | 0 monkeypatch violations across 10 fingerprinted framework entry points; 0 repair failures among 24 schedules | false |

## Native framework behaviour (24 schedules)

Outcome distribution across the 24 native schedules:

- `within_budget`: 9 schedules (all uninterrupted run-scoped controls, plus HITL run-scoped
  `at_limit` schedules).
- `run_scoped_hitl_overrun`: 3 schedules (HITL + run scope + `over_limit`, caps 1, 2, 3).
- `thread_second_turn_false_denial`: 12 schedules (every thread-scoped schedule: both
  interruption modes and both workloads at all three caps).

### Failure class 1: run-scoped limit resets on approval resumes

When the first turn demands `cap + 2` calls and approvals interrupt execution with
`HumanInTheLoopMiddleware` registered before `ModelCallLimitMiddleware`, every resume starts
a fresh run-scoped count. The limit never blocks a model call in turn one for any cap:

| Cap | Demand (cap+2) | Turn-1 model entries | Overrun beyond cap | Turn-1 tool actions | Approvals | Turn-2 entries | Counter trace |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 3 | 3 | +2 | 2 | 2 | 1 | 4 entries = 4 counter |
| 2 | 4 | 4 | +2 | 3 | 3 | 1 | 5 entries = 5 counter |
| 3 | 5 | 5 | +2 | 4 | 4 | 1 | 6 entries = 6 counter |

The same middleware order with `plain` (no interrupts) and `run` scope enforces every cap:
turn-one entries are exactly 1, 2 and 3 for caps 1, 2 and 3 on `over_limit` demand (and
`plain_run_overruns = 0`). HITL + run + `at_limit` also stays within budget in turn one
because the scripted workload asks for no more than `cap` calls, even though consumption is
not retained across resumes.

### Failure class 2: thread-scoped limit denies the next legitimate turn

Thread-scoped counting persists across turns in the checkpointer and enforces the cap
during turn one; turn one therefore exhausts the budget at all three caps, and the one-call
second turn is rejected before the fake model is entered:

| Scope + mode | Caps where turn 1 exhausts cap | Turn-2 demand | Turn-2 model entries |
|---|---|---:|---:|
| `plain` + `thread` (at_limit and over_limit) | 1, 2, 3 | 1 | 0 |
| `hitl` + `thread` (at_limit and over_limit) | 1, 2, 3 | 1 | 0 |

All 12 thread schedules show `turn2_calls == 0`. For HITL + thread + `over_limit`, turn one
also executed exactly `cap` approved tool actions (1/2/3) before the next model call was
blocked; the thread counter prevents the second turn in the same way.

### Counter trace agreement

Across all 24 native schedules, the independent fake-model entry count equals both the
streamed `ModelCallLimitMiddleware.after_model` increment count and the final persisted
`thread_model_call_count` (`counter_trace_mismatches = 0`). This matters because
`thread_model_call_count` is checkpointed while `run_model_call_count` is an
`UntrackedValue`, matching the mechanism reported in LangChain issue #42536.

## Reference turn-scoped middleware (24 repaired schedules)

`TurnQuotaMiddleware` is a real `AgentMiddleware` that stores the external turn identifier
and consumption in checkpointed graph state. In every one of the 24 repaired schedules:

- Turn-one model entries equal `min(demand, cap)`: `cap` for both `at_limit` and `over_limit`
  workloads at caps 1, 2, 3.
- Turn-two model entries equal 1, including every schedule whose first turn exhausted the
  cap.
- Per-turn checkpointed counters equal the independently counted entries; no excess calls,
  no false denials, no retried requests and no duplicate tool actions.
- In HITL + `over_limit` schedules, the repair stops after `cap` model entries and `cap`
  approved tool actions (1/2/3) instead of allowing `cap + 2` model entries.

Same-turn-id invocations without a new externally supplied identifier remain blocked after
the cap is reached; supplying a new `config["configurable"]["turn_id"]` resets consumption.
A missing or empty `turn_id` raises `ValueError` rather than silently starting a fresh
budget. No LangGraph/LangChain internals are monkeypatched (source-fingerprint audit clean).

## Minimal witnesses

| Failure class | Witness | Turn-1 calls | Turn-2 calls | Approvals | Smaller candidates tested / triggered | Replay |
|---|---|---:|---:|---:|---|---|
| `run_scoped_hitl_overrun` | cap 1, `hitl`, run scope, turn-1 demand 2 (shrunk from `cap + 2 = 3`), `turn2_demand = 1` | 2 (> cap 1) | 1 | 1 | 1 / 0 | exact signature match |
| `thread_second_turn_false_denial` | cap 1, `plain`, thread scope, `turn1_demand = 1`, `turn2_demand = 1` | 1 (= cap 1) | 0 | 0 | 0 / 0 | exact signature match |

The overrun witness shows that one approval is enough to reset the run counter: the first
tool call triggers an interrupt, and the resumed call returns the final response as model
entry 2. The denial witness needs no approvals and no tool action: a single at-limit final
call on turn one blocks the next one-call turn.

## Prior art, novelty status and limitations

**Prior art.** LangChain issue
[#42536](https://github.com/langchain-ai/langchain/issues/42536) (reported 2026-12-19, open
at the time of writing) directly reports run-level counters resetting across HITL resumes and
references the same `UntrackedValue` mechanism as issue #33684. The project's harness uses
the same middleware ordering as the issue's reproduction. The `ModelCallLimitMiddleware`
reference documents run and thread scopes, and the built-in middleware documentation
describes call limits and approval middleware. Related openbenchwork projects target
different behaviours: `approveonce` checks duplicate execution after approval, and
`retryceiling` measures retry amplification. The contribution here is the two-sided
logical-turn checker (excess execution and erroneous denial of a fresh turn), minimized
replayable witnesses, and a turn-scoped middleware reference verified over all 24 schedules.
No existing two-sided conformance suite of this kind was found in the bounded search
recorded in the proposal or during implementation; this novelty assessment is a bounded
search result, not proof of absence. The underlying reset bug is already publicly reported,
not newly discovered here.

**Limitations.**

- Results are specific to the pinned `langchain==1.7.0`, `langchain-core==1.9.5`,
  `langgraph==1.3.3`; a later upstream fix or change to `UntrackedValue`/hook ordering could
  change native outcomes. No other versions were tested.
- Middleware ordering is explicit: HITL is registered before the call limiter, matching
  issue #42536. Reverse ordering changes when `after_model` increments run, so results are
  not claimed for arbitrary middleware orderings. The repair is tested only with the same
  ordering.
- The experiment uses a deterministic `GenericFakeChatModel` subclass with no-op
  `bind_tools`, one harmless in-memory tool, `InMemorySaver`, and batched HITL decisions of
  type `approve` only. Edit/reject/respond decisions, multiple tools per model message,
  async paths, persistent checkpointers, network tools, real model inference and
  `ToolCallLimitMiddleware` were not exercised.
- Logical turn identity is an application responsibility: `TurnQuotaMiddleware` requires an
  explicit `turn_id` in runtime config and fails closed if it is absent. It does not infer
  turn boundaries from message content.
- The 24-schedule grid fixes caps at 1–3 and workloads at `cap` and `cap + 2`. Witness
  search adds smaller demand candidates (including demand `cap + 1` for the overrun witness)
  but does not explore larger matrices or longer conversations.
- No external adoption, maintainer response or upstream integration was sought or assumed;
  distribution is post-release only.
