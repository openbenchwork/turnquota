# turnquota

Verify agent budgets across human approval pauses.

`turnquota` checks both sides of logical-turn accounting for LangChain agents with
human-in-the-loop approvals:

- a run-scoped limit must not reset on every resume and allow more model calls than intended;
- a thread-scoped limit must not carry one request's consumption into the next legitimate
  user turn and deny work that should be allowed.

It replays 24 real schedules against pinned `langchain==1.7.0`, `langchain-core==1.9.5` and
`langgraph==1.3.3`, produces minimal replayable witnesses for both failure classes, and
verifies a reference `AgentMiddleware` that retains consumption across resumes and resets
only on a new externally supplied turn identifier.

## Gate snapshot (v0.1.0)

Pre-registered criteria live in [`GATE.md`](GATE.md); the automated result is
[`reports/gate.json`](reports/gate.json), recomputed from checked-in evidence by
`experiments/check_gate.py`.

**`gate_passed = true` · `all_success_passed = true` · `kill_triggered = false`**

| # | Criterion | Threshold | Observed | Passed |
|---|---|---|---|---|
| C1 | 24 schedules completed; independent model-entry count; classification and counter trace agree | `schedules == 24`, `unclassified_runs == 0`, `counter_trace_mismatches == 0` | 24, 0, 0 | true |
| C2 | Run-scoped HITL overrun at all caps for first-turn demand `cap + 2` | `hitl_run_overrun_caps == [1,2,3]` | `[1, 2, 3]` | true |
| C3 | Thread-level false denial of a one-call second turn at all caps; plain run controls enforce caps | `thread_false_denial_caps == [1,2,3]`, `plain_run_overruns == 0` | `[1, 2, 3]`, 0 | true |
| C4 | Turn-scoped repair allows `min(demand, cap)` on turn one and exactly one on turn two in every schedule | `repaired_schedules == 24`, `repair_excess_calls == 0`, `repair_false_denials == 0` | 24, 0, 0 | true |
| C5 | Minimal replayable witness per failure class; identical reports across two runs | `minimal_witness_classes == 2`, `witness_replay_failures == 0`, `repeat_equal == true` | 2, 0, true | true |

| Kill criterion | Observed | Triggered |
|---|---|---|
| K1 Either failure class cannot be reproduced | 2/2 reproduced (3 run-HITL overrun schedules, 12 thread false-denial schedules) | false |
| K2 Retried model request or replayed tool action | `retried_requests = 0`, `duplicate_actions = 0` | false |
| K3 Monkeypatching internals or repair fails a schedule | 0/10 fingerprinted callables changed; 0/24 repair failures | false |

Pinned versions: `langchain==1.7.0`, `langchain-core==1.9.5`, `langgraph==1.3.3`.
Seed: `1729`. Reports are deterministic and byte-identical across repeated runs and
regeneration.

### Key results

- **Run + HITL + `over_limit`**: all three caps overrun by 2 model calls. Turn-one entries
  are 3, 4 and 5 for caps 1, 2 and 3 (demand `cap + 2`), with 2, 3 and 4 approved tool
  actions respectively. Plain uninterrupted run-scoped controls enforce every cap
  (`turn1_calls == cap`, 0 overruns).
- **Thread scope**: all 12 thread-scoped schedules exhaust the cap in turn one and then
  reject the one-call second turn (`turn2_calls == 0`), at caps 1, 2 and 3, with and without
  approvals.
- **Reference repair**: all 24 repaired schedules allow exactly `min(demand, cap)` model
  entries on turn one and exactly 1 on turn two; 0 excess calls, 0 false denials, matching
  per-turn counters.
- **Minimal witnesses**: a run overrun witness at `cap=1`, HITL, run scope, turn-one demand
  2 (shrunk from `cap + 2 = 3`), 1 approval, 2 model entries; a thread false-denial witness
  at `cap=1`, plain, thread scope, demand 1 on both turns, 0 approvals, second turn 0 model
  entries. Both replay with identical failure signatures.
- **No retries or replays**: 0 retried model requests and 0 duplicate tool actions across
  all 24 native schedules, 24 repaired schedules and witness search/replay runs.

See [`reports/findings.md`](reports/findings.md) for the narrative and
[`docs/methodology.md`](docs/methodology.md) for exact operational definitions.

## Quick start

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/) (tested with uv 0.11.32).
Runtime is offline; no model weights, API keys, services or paid APIs are used.

```bash
uv sync --locked --extra dev

# Recompute the gate from checked-in evidence and write reports/gate.json
uv run python experiments/check_gate.py

# Verify reports/gate.json is fresh and passing (used in CI)
uv run python experiments/check_gate.py --check

# Deterministically regenerate all checked-in evidence from real runs
uv run python experiments/generate_reports.py --seed 1729

# Same experiment through the CLI; writes evidence to reports/ and gate to --report
uv run python -m turnquota gate --seed 1729 --report reports/gate.json

# Quality checks
uv run ruff check .
uv run pytest                 # all 47 tests (offline unit + live real-framework)
uv run pytest -m "not live"   # 24 offline unit/evidence tests
uv run pytest -m live         # 23 live real-framework tests
uv build
```

The proposal's original command form also works:
`python -m turnquota gate --seed 1729 --report gate.json`.

## CLI and API

### CLI

```text
python -m turnquota gate [--seed 1729] [--report reports/gate.json] [--reports-dir reports]
```

Runs the bounded experiment twice on fresh framework instances, writes `run_a.json`,
`run_b.json`, `schedules.json`, `witnesses.json` and the computed gate report. Exits 0 only
when the gate passed.

### Reference middleware

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from turnquota.middleware import TurnQuotaMiddleware

agent = create_agent(
    model,
    tools=[my_tool],
    middleware=[
        HumanInTheLoopMiddleware(interrupt_on={"my_tool": True}),
        TurnQuotaMiddleware(cap=3),
    ],
    checkpointer=InMemorySaver(),
)

# Supply a stable turn_id for every invocation that belongs to the same logical user turn,
# including approvals resumed with Command(resume=...). Use a new turn_id only for a new
# user request.
config = {"configurable": {"thread_id": "thread-1", "turn_id": "turn-1"}}
result = agent.invoke({"messages": [HumanMessage("do the task")]}, config=config)
# After an approval interrupt, resume with the SAME config / turn_id:
# agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config=config)
```

`TurnQuotaMiddleware` stores consumption in checkpointed graph state, so calls made before
an approval interrupt remain counted on resume. It resets only when `turn_id` changes and
raises `ValueError` if `turn_id` is missing or empty.

### Programmatic experiment API

```python
from turnquota.harness import run_schedule, run_native_matrix, run_repaired_matrix
from turnquota.gate import compute_gate, load_evidence
from turnquota.pipeline import write_reports

row = run_schedule(
    seed=1729,
    cap=2,
    interrupts="hitl",
    workload="over_limit",
    native_scope="run",
)
gate = write_reports("reports", seed=1729)
```

- `run_schedule(...)` executes one real two-turn schedule with a real
  `GenericFakeChatModel` subclass, `create_agent`, `InMemorySaver`, optional
  `HumanInTheLoopMiddleware`, and either native `ModelCallLimitMiddleware` or
  `TurnQuotaMiddleware`.
- `compute_gate(load_evidence(reports_dir))` recomputes the gate from evidence files.
- `find_and_replay_witness(seed, failure_class)` performs the deterministic witness search
  and fresh replay.

## Repository layout

```text
GATE.md                         pre-registered criteria, kill criteria, decision rule
src/turnquota/middleware.py     TurnQuotaMiddleware reference repair
src/turnquota/harness.py        real agent harness, 24-schedule matrices, classifier
src/turnquota/recorder.py       independent model-entry and tool-action recorder
src/turnquota/witnesses.py      minimal witness search/replay and integrity audit
src/turnquota/gate.py           evidence loading and gate recomputation
src/turnquota/pipeline.py       deterministic two-run report generation
src/turnquota/cli.py            python -m turnquota CLI
experiments/check_gate.py       automated gate check (--check for freshness)
experiments/generate_reports.py deterministic checked-in report regeneration
reports/                        checked-in evidence, gate.json, findings.md
tests/                          offline unit/evidence tests + live framework tests
docs/methodology.md             detailed methodology and bounded scope
```

## Honest prior art and limitations

- **Upstream issue already exists.** LangChain issue
  [#42536](https://github.com/langchain-ai/langchain/issues/42536) reports run-level
  counters resetting across HITL resumes via the same `UntrackedValue` mechanism (and
  reference to issue #33684). This project reproduces that class with a two-sided
  conformance checker and adds the complementary thread-scope false-denial class, minimized
  witnesses and a verified turn-scoped middleware. It does not claim discovery of the
  underlying reset bug. No existing two-sided conformance suite was found in the bounded
  search; absence is not proven.
- **Bounded scope.** Only caps 1–3, two user turns, one harmless in-memory tool, one tool
  call per non-final model entry, `approve` decisions, batched HITL, `InMemorySaver` and
  the exact pinned framework versions were exercised. Async execution, persistent databases,
  multiple tools per message, edit/reject/respond decisions, `ToolCallLimitMiddleware`,
  `exit_behavior="error"`, and real model inference were not tested.
- **Middleware ordering matters.** The harness registers `HumanInTheLoopMiddleware` before
  `ModelCallLimitMiddleware`, matching the upstream reproduction ordering; LangChain runs
  `after_model` hooks in reverse registration order. Results are not claimed for arbitrary
  orderings.
- **Turn identity is explicit.** The repair does not infer logical turns; callers must pass
  `config["configurable"]["turn_id"]` and keep it stable across approval resumes. Missing
  turn ids fail closed.
- **Version sensitivity.** A future upstream fix may change native outcomes; results are
  tied to the pinned versions in `uv.lock` and recorded in `reports/gate.json`.
- No external adoption, maintainer acceptance, stars or downloads are part of the gate;
  distribution is post-release only.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
