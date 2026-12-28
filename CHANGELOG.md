# Changelog

All notable changes to `turnquota` are documented here.
This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/).

## [0.1.0] — 2026-12-28

Initial release. Gate-first MVP verified before publication (`reports/gate.json`:
`gate_passed = true`, no kill criteria triggered).

### Added

- Pre-registered gate (`GATE.md`) with five success criteria and three kill criteria copied
  from the selected proposal, operational definitions, and automated recomputation.
- Real offline LangChain/LangGraph harness pinned to `langchain==1.7.0`,
  `langchain-core==1.9.5`, `langgraph==1.3.3`: `RecordingFakeChatModel` subclass of
  `GenericFakeChatModel`, real `create_agent`, real `InMemorySaver`, real
  `HumanInTheLoopMiddleware` and `ModelCallLimitMiddleware`, and a deterministic harmless
  in-memory `@tool` probe.
- 24-schedule native matrix (caps 1/2/3 × plain/HITL × at-limit/over-limit × run/thread) and
  matching 24-schedule repaired matrix.
- Independent recorder for actual model entries, tool actions, retried model requests and
  duplicate tool actions, plus native/repaired counter trace checks.
- `TurnQuotaMiddleware` reference repair: checkpointed per-turn consumption that survives
  approval resumes, resets only on a new externally supplied `config["configurable"]["turn_id"]`,
  and fails closed when the turn id is missing.
- Deterministic minimal witness search and fresh replay for both failure classes
  (`run_scoped_hitl_overrun` and `thread_second_turn_false_denial`).
- Automated gate check `experiments/check_gate.py` reading checked-in evidence and emitting
  `reports/gate.json` with per-criterion `{id, description, threshold, observed, passed}`,
  kill `{id, description, observed, triggered}`, `all_success_passed`, `kill_triggered`,
  `gate_passed`, and evidence SHA-256 hashes; `--check` rejects stale/tampered/failed gates.
- Deterministic regeneration pipeline (`experiments/generate_reports.py`, `python -m turnquota
  gate`) producing byte-identical `run_a.json` / `run_b.json`, `schedules.json`,
  `witnesses.json`, and `gate.json`; checked-in reports and `reports/findings.md`.
- Framework integrity audit fingerprinting ten LangChain/LangGraph callables before and
  after each experiment to detect monkeypatching.
- 47 pytest tests (24 offline unit/evidence, 23 live real-framework; zero skips), ruff clean,
  `uv build` clean, GitHub Actions CI with offline and live jobs plus gate freshness, and
  Apache-2.0 license.

### Notes

- Underlying run-scoped reset across HITL resumes is already publicly reported in LangChain
  issue #42536 (open at release); this project contributes the two-sided checker, minimal
  witnesses and a turn-scoped middleware reference, not a claim of discovering that bug.
- Bounded scope: caps 1–3, two user turns, one tool, batched HITL `approve` decisions,
  `InMemorySaver`, fixed middleware ordering `[HITL, limiter]`, offline fake model only.
