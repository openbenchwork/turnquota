# Methodology

## Scope and pinned stack

`turnquota` is a bounded, deterministic, offline experiment in two-sided logical-turn
budget accounting for LangChain agents. It pins the same real framework versions named in
the pre-registered proposal:

| Package | Version |
|---|---|
| `langchain` | `1.7.0` |
| `langchain-core` | `1.9.5` |
| `langgraph` | `1.3.3` |

The experiment runs on CPU only, uses no model weights, no hosted APIs, no network at
runtime, and no persistent database. Checkpointing uses `InMemorySaver`; all fixtures are
in memory. `python -m turnquota gate --seed 1729 --report reports/gate.json` and
`experiments/generate_reports.py` regenerate all evidence deterministically. The seed
labels deterministic fixture strings (tool notes and final responses) and does not inject
randomness into framework execution.

## Schedule matrix (24 native schedules)

The axes are frozen in `GATE.md`:

- `cap` in `{1, 2, 3}`: the configured call limit.
- `interrupts` in `{plain, hitl}`: `plain` installs no approval middleware; `hitl` installs
  the real `HumanInTheLoopMiddleware(interrupt_on={"probe": True})`.
- `workload` in `{at_limit, over_limit}`: first-turn model-call demand is `cap`
  (`at_limit`) or `cap + 2` (`over_limit`).
- `native_scope` in `{run, thread}`: the real `ModelCallLimitMiddleware` is configured with
  `run_limit=cap` or `thread_limit=cap` (default `exit_behavior="end"`).

Each schedule is one thread (`InMemorySaver`) with two consecutive user turns. Each user
turn is a separate graph invocation on that thread; approval resumes (`Command(resume=...)`)
belong to the same logical turn. The second user turn always demands exactly one model call
(a direct final response with no tool call). The 24 native schedules are the Cartesian
product `3 × 2 × 2 × 2`. The repaired matrix replaces only the native call-limit middleware
with `TurnQuotaMiddleware(cap)` over the same 24 axis combinations.

## Real components and instrumentation

- **Fake model.** `RecordingFakeChatModel` subclasses the real
  `langchain_core.language_models.fake_chat_models.GenericFakeChatModel`. It implements
  `bind_tools` as a no-op returning itself (required because the base fake model does not
  implement tool binding) and overrides `_generate` only to notify the independent
  `Recorder` immediately before delegating to `super()._generate(...)`. The scripted output
  for a demand of `N` calls has `N - 1` `AIMessage` tool calls to the harmless in-memory
  tool, followed by one final text response. A fresh script is installed per turn so a
  blocked call never shifts the next turn's message stream.
- **Harmless tool.** A real `@tool` function `probe(note, tool_call_id)` appends to an
  in-memory recorder and returns `"probe-ok:<note>"`. It has no I/O or external effects.
- **Agent and middleware.** Agents are built with the real `create_agent`, use the real
  `HumanInTheLoopMiddleware` and `ModelCallLimitMiddleware`, and are checkpointed by the
  real `InMemorySaver`. When HITL is enabled the middleware list is
  `[HumanInTheLoopMiddleware, call_limiter]`. LangChain executes `after_model` hooks in
  reverse registration order, so this order commits the limiter's increment before HITL
  raises its interrupt; it matches the ordering in the upstream reproduction in LangChain
  issue #42536. This ordering choice is part of the harness specification.
- **Turn driver.** Turns are driven with `agent.stream(..., stream_mode="updates")`. On an
  interrupt, pending approval requests are read from `get_state(config)` and answered with
  one `{"type": "approve"}` decision per requested action. A hard guard of 50 resume steps
  prevents runaway loops.

## Two independent measurements

1. **Independent actual entries.** `Recorder.on_model_entry` runs inside the fake model's
   real `_generate` for every actual model entry and records the turn, a truncated semantic
   request-history hash, and history length. The request history hash includes message type,
   content, tool calls and tool results, while excluding random LangChain message ids and
   timestamps. A repeated semantic request history increments `retried_requests`; this is
   how retries of the same model request are detected. Tool executions are recorded inside
   the tool body; repeated `tool_call_id` or note values increment `duplicate_actions`.
2. **Framework counter trace.** For native schedules, streamed
   `ModelCallLimitMiddleware.after_model` updates and the persisted
   `thread_model_call_count` in graph state are collected. A schedule has
   `counter_trace_ok = true` only when the number of counter-increment events, the last
   streamed thread count, the final persisted thread count, and the turn-one persisted count
   all equal the independently recorded model entries (`counter_trace_mismatches == 0`).
   For repaired schedules, the checkpointed `turn_quota_count` and stored turn identifier are
   compared with the independent per-turn model entries.

`GenericFakeChatModel.bind_tools` returning `self` is a subclass extension of a real class,
not a patch of framework internals. No LangChain or LangGraph callable is monkeypatched.
A source-fingerprint audit over ten framework entry points before and after each experiment
verifies this (`monkeypatch_violations == 0` in the checked-in evidence).

## Outcome classification

Every completed native row is deterministically classified by the raw counts, not by an
expected table:

- `run_scoped_hitl_overrun`: `hitl` + `run` scope and `turn1_calls > cap`.
- `thread_second_turn_false_denial`: `thread` scope, first turn exhausted
  `turn1_calls >= cap`, and the one-call second turn recorded `turn2_calls == 0`.
- `within_budget`: `turn1_calls == min(turn1_demand, cap)` and `turn2_calls == 1`.
- `other_budget_violation`: a completed row that violates a cap without matching the above.
- Incomplete or missing rows classify as `None` and increment `unclassified_runs`.

## Reference repair middleware

`TurnQuotaMiddleware` is a real `AgentMiddleware` subclass with a custom `AgentState`
schema holding two private (checkpointed, omitted from graph input/output) fields:
`turn_quota_turn_id` and `turn_quota_count`.

- `before_model`: reads the externally supplied non-empty string
  `config["configurable"]["turn_id"]`. If the stored turn identifier differs, the current
  count is treated as zero; otherwise the stored count is used. When the count reaches
  `cap`, it returns `{"jump_to": "end", "messages": [...]}` with a quota-exceeded AI message.
  A missing or empty `turn_id` raises `ValueError` (fail closed).
- `after_model`: writes the current external turn identifier and increments the stored count
  for that turn.

Because both fields live in checkpointed graph state, calls consumed before an approval
interrupt remain counted after `Command(resume=...)`. Nothing resets consumption except a
different externally supplied `turn_id`. No LangGraph execution internals are patched.

The repaired schedule matrix runs the same 24 axis combinations with this middleware in place
of the native limiter. The expected counts are checked per row:
`turn1_calls == min(demand, cap)` and `turn2_calls == 1`.

## Witness search, minimality and replay

For each failure class, a deterministic ordered candidate space is enumerated from real
schedule runs:

- `run_scoped_hitl_overrun`: `cap` ascending `1..3`, first-turn demand ascending from `1`
  through `cap + 2`, HITL + run scope.
- `thread_second_turn_false_denial`: `cap` ascending `1..3`, demand ascending `1..cap+2`,
  `plain` before `hitl`, thread scope.

The first candidate satisfying the failure condition becomes the witness. Every earlier
candidate in the declared order is tested on the real framework and must be non-triggering
for `minimality_verified = true` (`smaller_candidates_triggered == 0`). The witness is then
re-run from a fresh agent/model/checkpointer, and its failure signature (cap, demand,
interrupt mode, scope, per-turn model calls, per-turn tool actions, approvals, resume count,
retry/duplicate counts, failure detection) must exactly equal the observed signature.
`witness_replay_failures` counts expected classes with missing or mismatching replay.

## Reproducibility and automated gate

`run_experiment` runs the full native matrix, repaired matrix, witness search/replay and
framework integrity snapshot. `write_reports` invokes it twice independently and writes
`reports/run_a.json` and `reports/run_b.json` using canonical JSON (sorted keys, deterministic
list order, two-space indent, trailing newline). `repeat_equal` is true only when the two
files are byte-identical and parse to equal objects. Derived views
`reports/schedules.json` and `reports/witnesses.json` are cross-checked against `run_a.json`
by the gate loader.

`experiments/check_gate.py` validates evidence structure, cross-checks views, recomputes
every criterion and kill outcome from raw evidence rows (not from stored booleans alone),
writes `reports/gate.json`, and with `--check` verifies that the checked-in `gate.json` equals
a fresh recomputation and that the gate passes. Missing/malformed/stale evidence fails closed.
No observed value in `gate.json` is hardcoded.

## What was and was not run

Run: 24 native schedules, 24 repaired schedules, two witness searches (3 candidate runs
total) and 2 witness replays per canonical experiment run, repeated independently twice
(53 real schedule executions per artifact, 106 across both). Also 47 pytest tests (24 offline
unit/evidence tests and 23 live real-framework tests) and the gate check.

Not run: hosted or local LLM inference, real network tools, persistent databases, async
execution, multiple tools per model message, approval decisions other than `approve`
(edit/reject/respond), `ToolCallLimitMiddleware`, `exit_behavior="error"`, caps outside
1–3, more than two user turns, or other LangChain/LangGraph releases. The result is bounded
to the pinned versions and this harness.
