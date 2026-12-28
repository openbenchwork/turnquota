# AGENTS.md — turnquota

Project-specific instructions for agents working in `projects/turnquota`.

## What this project is

Bounded, offline conformance checker for logical-turn model-call budgets in LangChain
agents across human approval interrupts. It is a standalone openbenchwork project, not part
of `orb`, `ops`, or `xrtm`.

## Commands

```bash
uv sync --locked --extra dev
uv run python experiments/check_gate.py            # recompute reports/gate.json
uv run python experiments/check_gate.py --check    # verify fresh + passing
uv run python experiments/generate_reports.py      # regenerate all checked-in reports
uv run python -m turnquota gate --seed 1729 --report reports/gate.json
uv run ruff check .
uv run pytest
uv run pytest -m "not live"
uv run pytest -m live
uv build
```

## Layout

- `src/turnquota/middleware.py`: `TurnQuotaMiddleware` reference repair (real `AgentMiddleware`).
- `src/turnquota/harness.py`: real `create_agent` schedule runner, native/repaired 24 matrices.
- `src/turnquota/recorder.py`: independent fake-model entry and tool-action recorder.
- `src/turnquota/witnesses.py`: minimal witness search/replay + framework integrity audit.
- `src/turnquota/gate.py`: evidence validation + gate recomputation.
- `src/turnquota/pipeline.py`: two-run canonical report writer.
- `experiments/check_gate.py`: authoritative gate check (`--check` fails on stale/tampered/failed).
- `reports/`: checked-in evidence (`run_a.json`, `run_b.json`, `schedules.json`,
  `witnesses.json`, `gate.json`, `findings.md`).
- `tests/test_unit.py` (offline marker-free) and `tests/test_live_framework.py` (`live` marker).

## Rules and gotchas

- `GATE.md` thresholds and kill criteria are frozen from the pre-registered proposal. Never
  weaken them or hardcode observed gate values; every value in `gate.json` must be
  recomputed from real runs/checked-in evidence by `check_gate.py`.
- Pinned real versions: `langchain==1.7.0`, `langchain-core==1.9.5`, `langgraph==1.3.3`.
  Do not replace real framework execution with mocks. `GenericFakeChatModel` subclassing
  (no-op `bind_tools` + recording `_generate`) is the intended model fixture.
- Middleware order in the harness is `[HumanInTheLoopMiddleware, call_limiter]` to match the
  upstream issue #42536 reproduction; LangChain runs `after_model` hooks in reverse
  registration order. Keep this explicit in methodology/limitations.
- Do not monkeypatch LangChain/LangGraph internals; the integrity audit fingerprints ten
  framework callables before/after each experiment and must stay clean.
- CPU-only, offline runtime, no model weights, no paid APIs, no secrets, no services or
  listeners. Do not write outside this project directory. Scratch artifacts belong under
  ignored `.runtime/`; checked-in reports must be regenerated with
  `experiments/generate_reports.py`, never hand-edited.
- Reports must stay deterministic: canonical JSON, no timestamps, random ids, or paths.
  `reports/run_a.json` and `reports/run_b.json` must be byte-identical; the live tests check
  deterministic regeneration against checked-in reports.
- Keep at least 47 meaningful tests (zero skipped); CI runs offline tests, live tests,
  gate freshness, ruff, and build on `ubuntu-latest`.
- Gate decision: only release if `gate_passed == true` and no kill triggered.
