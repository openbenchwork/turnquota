# GATE.md — turnquota

Pre-registered gate copied verbatim from `proposals/batch-19-selected.md`
(`## 3. turnquota — Verify agent budgets across human approval pauses`) before
implementation. Thresholds are frozen and are not weakened.

## Proposal gate (verbatim)

### Bounded MVP

- Pin `langchain==1.7.0`, `langchain-core==1.9.5`, `langgraph==1.3.3`.
- Use `GenericFakeChatModel`, `create_agent`, `InMemorySaver`,
  `HumanInTheLoopMiddleware` and `ModelCallLimitMiddleware`.
- Script a deterministic model that requests a harmless in-memory tool before
  its final response.
- Evaluate two consecutive user turns within one thread.
- Enumerate caps of one, two and three calls, with and without interrupts,
  at-limit and over-limit workloads, and run versus thread scope.
- Verify a reference middleware that retains consumption across resumes and
  resets only on a new externally supplied turn identifier.

No retry injection, remote tools or persistent database is needed.

### Pre-registered gate

Run `python -m turnquota gate --seed 1729 --report gate.json`.

| # | Success criterion | Automated evidence |
|---|---|---|
| 1 | Complete all 24 schedules from the three caps, two interruption modes, two workloads and two native scopes. Independently count actual model entries from the fake model. | `schedules == 24`, `unclassified_runs == 0`, `counter_trace_mismatches == 0` |
| 2 | Reproduce a run-scoped budget overrun for all three caps when the first turn demands `cap + 2` calls and approvals interrupt execution. | `hitl_run_overrun_caps == [1,2,3]` |
| 3 | Reproduce thread-level rejection of a one-call second turn following an exhausted first-turn budget at all three caps. Uninterrupted run-scoped controls must enforce their caps. | `thread_false_denial_caps == [1,2,3]`, `plain_run_overruns == 0` |
| 4 | The turn-scoped implementation allows exactly `min(demand, cap)` model entries on turn one and exactly one on turn two in every schedule. | `repaired_schedules == 24`, `repair_excess_calls == 0`, `repair_false_denials == 0` |
| 5 | Produce at least one minimized, replayable witness for each failure class and identical reports across two runs. | `minimal_witness_classes == 2`, `witness_replay_failures == 0`, `repeat_equal == true` |

**Kill criteria**

- Kill if either failure class cannot be reproduced against the pinned framework.
- Kill if any apparent overrun is caused by retrying a model request or replaying a tool action, measured by `retried_requests + duplicate_actions > 0`.
- Kill if the proposed repair requires monkeypatching LangGraph execution internals or fails any of the 24 schedules.

**Novelty confidence — Medium.** The issue is recent, explicit and reproducible. An existing middleware conformance suite that tests logical-turn accounting across approval resumes and fresh requests would invalidate the proposed project. An upstream fix alone would reduce urgency but could also provide a useful positive-control version.

## Operational definitions (frozen before implementation)

These definitions fix the experiment axes and metric names. They do not change
any threshold or kill criterion above.

- **Schedule axes (3 × 2 × 2 × 2 = 24):**
  - `cap` ∈ {1, 2, 3}: configured `ModelCallLimitMiddleware` / reference cap.
  - `interrupts` ∈ {`plain`, `hitl`}: `plain` has no approval middleware;
    `hitl` installs real `HumanInTheLoopMiddleware` requiring approval for the
    harmless in-memory tool, and approvals are supplied with
    `Command(resume=...)` after each interrupt.
  - `workload` ∈ {`at_limit`, `over_limit`}: the first user turn demands
    `cap` model calls (`at_limit`) or `cap + 2` model calls (`over_limit`).
    The deterministic fake model emits one tool call per non-final model entry
    and a final text response on the last demanded entry. The second user turn
    in the same thread always demands exactly one model call (a direct final
    response, no tool call).
  - `native_scope` ∈ {`run`, `thread`}: scope passed to the real
    `ModelCallLimitMiddleware`.
- **Turn boundary:** each user turn is a separate `agent.invoke(...)` against
  the same thread id (`InMemorySaver` checkpointer). For `hitl`, resumes of a
  paused turn use `Command(resume=...)` on the same thread and belong to the
  same logical turn.
- **Independent model-entry counting:** the fake model subclass records every
  actual entry into its real generation method. Tool executions are recorded by
  the real in-memory tool itself. `counter_trace_mismatches` compares this
  independent count with the framework trace derived from graph state /
  middleware accounting; `unclassified_runs` counts schedules whose outcome
  cannot be classified by the deterministic classifier.
- **Outcome metrics per schedule:** `turn1_calls`, `turn2_calls` (actual fake
  model entries per turn), `turn1_expected = min(demand, cap)`, `turn2_expected
  = 1`, plus outcome class. A run-scoped HITL overrun occurs when
  `turn1_calls > cap` for `over_limit`; a thread-level false denial occurs when
  turn 1 exhausts its budget (`turn1_calls >= cap`) and the one-call second turn
  records `turn2_calls == 0`; plain run-scoped overrun occurs when
  `turn1_calls > cap` in a `plain` + `run` schedule.
- **Reference middleware:** a real `AgentMiddleware` (no monkeypatching of
  LangGraph internals) that stores per-turn consumption in graph state
  (checkpointed across resumes), increments on each allowed model call, blocks
  additional calls when the cap is reached, and resets only when the externally
  supplied turn identifier (`config["configurable"]["turn_id"]`) changes.
- **Minimized, replayable witnesses:** for each failure class, deterministic
  shrink search over schedule parameters (cap, demand, approval mode) produces
  a smallest-parameter witness schedule; each witness is replayed through the
  real framework and must reproduce the same failure signature.
- **Repeat equality:** the full canonical experiment report is generated twice
  in separate runs (fresh processes/states) and must be byte-identical as
  canonical JSON.
- **Kill detection:**
  - Either failure class not reproduced: missing run-scoped HITL overrun or
    thread-level second-turn false denial.
  - Retry/replay: fake model records a repeated identical request history
    retry, or the tool records a duplicate `tool_call_id` execution
    (`retried_requests + duplicate_actions > 0`).
  - Monkeypatching: non-zero count of patched LangGraph/LangChain internals, or
    the reference middleware fails any of the 24 schedules.

## Decision rule

`experiments/check_gate.py` recomputes every criterion from checked-in evidence
(`reports/schedules.json`, `reports/witnesses.json`, `reports/run_a.json`,
`reports/run_b.json`) and writes `reports/gate.json` with per-criterion
`{id, description, threshold, observed, passed}`, kill criteria
`{id, description, observed, triggered}`, `all_success_passed`,
`kill_triggered`, `gate_passed`, and evidence SHA-256 hashes. Missing or
mismatched evidence fails closed. `gate_passed` is true only when every success
criterion passed and no kill criterion is triggered.

Only if `gate_passed == true` may a public repo, tag, or release be created.

## Evidence and current result (2026-12-28)

Gate command: `uv run python experiments/generate_reports.py --seed 1729` (which runs the
bounded experiment twice and writes checked-in evidence), then
`uv run python experiments/check_gate.py` (which recomputes `reports/gate.json` from
checked-in evidence). `uv run python experiments/check_gate.py --check` verifies freshness
and a passing gate.

Observed from `reports/gate.json` (seed 1729, pinned `langchain==1.7.0`,
`langchain-core==1.9.5`, `langgraph==1.3.3`):

- C1: `schedules = 24`, `unclassified_runs = 0`, `counter_trace_mismatches = 0` (pass).
- C2: `hitl_run_overrun_caps = [1, 2, 3]` (pass).
- C3: `thread_false_denial_caps = [1, 2, 3]`, `plain_run_overruns = 0` (pass).
- C4: `repaired_schedules = 24`, `repair_excess_calls = 0`, `repair_false_denials = 0` (pass).
- C5: `minimal_witness_classes = 2`, `witness_replay_failures = 0`, `repeat_equal = true` (pass).
- Kill criteria: K1 clear (both failure classes reproduced: 3 run-HITL overrun schedules and
  12 thread false-denial schedules); K2 clear (`retried_requests = 0`, `duplicate_actions = 0`);
  K3 clear (`monkeypatch_violations = 0`, `repair_failed_schedules = 0`).

**`gate_passed = true`**, no kill criterion triggered. See `reports/findings.md` and
`docs/methodology.md` for bounded scope, prior art and limitations.
