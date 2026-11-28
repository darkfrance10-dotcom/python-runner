# PROJECT PREDATOR — DEVELOPMENT STATUS

Branch: `predator-v2` (base: `e8160e1`, main at mission start). Live v1 untouched on `main`.
Mission file: `predator/MISSION.md` (18 parts + hard infra constraints).
Last update: 28 Nov 2026 ~16:30 CET — Stage 1 DONE (data layer, probe verdict, state store).

## Stage 0 — Audit (Part 2) — DONE (28 Nov 2026)
- Full audit of the v1 prototype (`predator/`, 2,387 lines incl. tests): every `.py`, config, README, tests read; test suite run; secrets grepped (0 found); targeted runtime probes (HMM fit cost, Platt bug, drawdown-across-restart, warm-up arithmetic).
- Deliverable: `predator/AUDIT.md` (findings + architecture plan for v2).
- **Test baseline: 25/25 pass** when run from `predator/` with proxy env vars unset (69.0 s); **21/25** when run from the repo root as specified — the 4 failures are harness/environment artefacts, not product bugs (2 cwd-dependent tests, 2 bot tests crashing on this VM's bracketed-IPv6 `no_proxy` entries breaking httpx at `PredatorBot` construction — a real startup risk, F-01).
- **Top findings (see AUDIT.md §4 for file:line evidence):**
  - F-01 HIGH — `PredatorBot` construction crashes on hostile proxy env vars (startup-killer).
  - F-02 HIGH — drawdown/daily-loss budgets silently reset on every restart (measured 2.04% → 0.0%).
  - F-03 HIGH — no learned state survives a 6 h relay; ~3 h re-warm out of every 6 h (regime 2.78 h + skill gate 2.5 h); saved HMM JSON is never loaded (`from_dict` has 0 callers).
  - F-04 HIGH — down-side Platt calibrator trains on its own calibrated output (feedback loop); `raw_p_down` never stored.
  - F-05 HIGH — forced-flow priors unvalidated and half-dead in spot-only mode; forced model can never trade alone (confidence 0.3 < conf_min 0.4).
  - F-06 HIGH — `RiskManager` mixes wall clock into event time; daily-loss limit broken in backtests.
  - F-07 HIGH — halt is latching with no reset path, yet evadable by restart (combines with F-02).
  - F-08…F-22 MEDIUM/LOW — pooled cross-symbol models without notional normalization; "limit" entries are market orders; no multiple-testing correction; inflated Sharpe on 60 s curve; unpruned order dict / prediction + equity tables; futures defaults point at dead 451 endpoints; no sequence validation / mixed clocks; HMM fit blocks loop 0.83 s and never refits; cwd-dependent suite + coverage holes; misc (recorder flush, notifier drop, unpinned deps, Telegram-required startup).
- **What v1 gets right (kept):** paper-only guard, single event path live==replay==backtest, causal executor, honest overlap-adjusted confidence gate (0 trades on null market), leakage-free skill evaluation, restart-safe portfolio, Telegram-never-stops-engine, complete backtesting toolbox.
- **Stage 1 prerequisites uncovered by the audit:**
  1. Probe Bybit + OKX public WS/REST reachability from a GitHub Actions runner FIRST (same method as `probe_binance.py`, serialized) — decides whether perps live on runners or need a non-US VPS.
  2. Model-state persistence design lands in Stage 1/2 (not later): Stages 3–8 depend on it.
  3. Start recording live data on day one of Stage 1 — Stage 10 (backtesting on real data) needs the recordings.
  4. Futures endpoints must default to empty (spot-only unless explicitly configured); per-feed health reporting.
  5. Test harness must become cwd-independent and proxy-proof before Stage 13.

## Stage 1 — Data layer (Part 6) — DONE (28 Nov 2026)

### 1a. Probe: Bybit + OKX from a GitHub Actions runner — DONE
- Script `predator/probe_exchanges.py` + workflow `.github/workflows/probe-exchanges.yml`
  (workflow_dispatch + push trigger on `predator-v2`; the dispatch API 404s for
  workflows that exist only on a non-default branch — recorded in AUDIT.md §7).
- **Run 46155771441** (headSha `dcef528`, 28 Nov 2026 ~14:39 UTC, success): **7/10 OK**.
  - **OKX: FULLY REACHABLE** — REST 200 ×3 (tickers 227 ms, books 183 ms,
    funding-rate 144 ms) + WS OK 575 ms (trade received). **Primary perps source.**
  - **Bybit: WS-ONLY** — WS OK 590 ms (orderbook snapshot); REST 403 ×3
    (CloudFront country block, 15–99 ms). Secondary source; REST best-effort.
  - Binance Vision control: REST 200 (466 ms) + WS OK (1196 ms).
- **VERDICT: NO non-US VPS needed for perps data.** OKX covers funding, OI,
  mark price, liquidations and klines from US runners. The v2 design still
  degrades to spot-only (Binance Vision) if both perps sources die.
- Full table + caveats: `predator/AUDIT.md` §7. Artifact `probe-exchanges-results`.
- Local-VM probe is NOT authoritative for WS (this VM's egress blocks all WS
  handshakes, including the known-good Vision control).

### 1b. Exchange-independent data layer — DONE
- `predator/data/types.py`: frozen dataclasses Trade, BookUpdate, Funding,
  OpenInterest, MarkPrice, Liquidation, Kline — exchange ts + ingest ts kept
  separate (audit F-14), JSONL-serializable with a type tag.
- `predator/data/adapters/`: common async interface (`ExchangeAdapter`) with
  injectable REST/WS transports (no real network in unit tests). `BinanceVisionAdapter`
  (spot anchor), `BybitAdapter` (perp, WS-primary, REST soft-fails on 403),
  `OkxAdapter` (perp, primary; `BTCUSDT` ↔ `BTC-USDT-SWAP`). An unreachable
  exchange fails soft (`AdapterUnavailable`, feed marked down, never a crash).
  Real-payload check: `predator/live_check_adapters.py` (runner job
  `live-adapters` in the probe workflow) — **ALL OK on run 46158929699**
  (28 Nov 2026 ~15:16 UTC, headSha `c755746`): OKX funding/OI/mark/klines
  REST parse real payloads, OKX WS (:443) + Bybit WS stream real events,
  Bybit REST soft-fails 403 as designed. Two real bugs found + fixed by
  this check: OKX mark-price endpoint was `/market/mark-price` (404; correct
  is `/public/mark-price` + `/market/ticker` fallback) and Bybit linear has
  no `liquidation.*` WS topic (one bad topic rejects the whole subscribe —
  now fails loud instead of hanging); OKX `liquidation-orders` subscribes
  by `instType`, not `instId`.
- `predator/data/stream.py`: `StreamManager` — one task per (adapter, symbol),
  reconnect with exponential backoff (1 s ×2, cap 60 s), heartbeat/staleness,
  sequence validation (OKX `prev_seq` exact chaining; Bybit/Binance monotonic
  seq), duplicate detection (trade-id set, stale book drops), clock-offset
  median per feed, queue-full drops counted (never blocking the socket).
  Gaps are logged + flagged (`needs_resync`), NEVER filled with invented data.
- `predator/data/store.py` + `replay.py`: append-only JSONL under
  `state/predator/raw/` (gitignored — raw ticks never belong in git), one file
  per UTC day + 256 MB rotation, fsync every 500 writes; `replay_files()` /
  `Replay` yield exactly the recorded events in order, no wall-clock dependence.
  The DataLayer writes to the store only AFTER a successful dequeue, so the
  recording is exactly what the engine saw (audit F-14 fix).
- `predator/data/feed.py`: `DataLayer` supervisor — starts safely with ANY
  subset of feeds, including zero; serves spot when all perps are down.
- v1 paths untouched and working: `engine/market_data.py`, `Recorder`,
  `replay()` keep running (suite green).

### 1c. Versioned learned-state store — DONE
- `predator/data/state_store.py`: SQLite `state/predator/state.db`
  (schema_versioned, WAL), `save_state(name, version, payload_json, run_id)` /
  `load_state(name, expected_version=None)` / `list_states()` / `delete_state()`.
  Writes are single transactions (atomic); old versions load with a warning
  flag, corrupt payloads return None with a warning — never a crash.
  Round-trip + version-mismatch + corruption + reopen-persistence all tested.

### 1d. Tests — DONE
- New `predator/tests/test_data_layer.py`: 20 tests — adapter conformance on
  canned real-shaped messages (all 3 venues), REST typed results + soft fails,
  reconnect/backoff delay sequence [1, 2, 4], OKX + monotonic sequence gaps,
  duplicate trade/book drops, clock-offset health, raw-store write + replay
  equality + rotation, state-store round-trip/version/corruption/reopen,
  proxy-proof bot construction (F-01), DataLayer zero-adapter + perps-down
  degradation with replay equality.
- Harness fixes (audit F-16/F-01, tests strengthened, not weakened):
  `predator/tests/conftest.py` (sys.path anchored on the file + proxy-env
  sanitizer that strips bracketed-IPv6 proxy vars at collection time);
  `test_core.py` path + `test_engine.py` glob anchored on `Path(__file__)`.
- **Full suite: 45/45 pass from repo root** (`python3 -m pytest predator/tests/ -q`,
  69.08 s) **AND 45/45 from inside `predator/`** (69.97 s) — the audit's
  baseline was 25/25 (clean env, from `predator/`) / 21/25 (repo root).
  Also 45/45 with hostile bracketed-IPv6 `no_proxy` set (70.35 s).
  Venv: `/tmp/pred-audit-venv` (Python 3.12.3, pytest 9.2.0).

### Stage 1 — what remains / deferred
- Raw recording at production rate is NOT started yet (no v2 engine consumes
  the layer); Stage 10 needs recordings — start the recorder when the first
  v2 runtime exists (Stage 2/8), or run `DataLayer` standalone to record.
- Bybit OI has no public WS topic: OI comes from OKX only while Bybit REST
  is 403'd. If OKX ever dies too, OI is unavailable (logged, not faked).
  Bybit liquidations have no public-linear WS topic either (same reason);
  OKX is the liquidation source on both REST and WS.
- `data_ok` per-feed health is exposed by `DataLayer.health()`; wiring it
  into the v2 engine's entry gate is Stage 8 work (v1's `market_data.py`
  watchdog is untouched).

### Stage 2 prerequisites (now satisfied)
- Learned-state store exists and is tested → Stage 2 can persist OFI/logit/
  Platt/HMM state from day one (audit F-03).
- Perps source decided: OKX primary, Bybit WS secondary, Vision spot anchor.
- Data layer serves typed events + deterministic replay for backtests.

## Stage 2 — LPI engine (Part 3) — IN PROGRESS (28 Nov 2026)

### 2.0 Integration of the Claude delivery — DONE (28 Nov 2026, this stage)

**Delivery:** Zod's agent (Claude) delivered a fresh minimal core (LPI v0,
online logit, Arbiter v0, Survivor, paper execution, backtest, synthetic
replay) as `incoming/stage1-claude/` (commit `2d5cfe0`, "unverified merge,
integration pending"). The directory is kept FROZEN as the unmodified
delivery snapshot (provenance); the integrated copy lives in `predator/core/`.

**Layout decision (recorded — the shadowing trap):** the delivery is a
package named `predator/` while v1 has flat modules in `predator/` (incl.
flat `predator/config.py`) and no `__init__.py` at the v1-tree root. Placing
it at `predator/predator/` would make `from predator.config import Config`
resolve to the OLD flat v1 `config.py` from the repo root but to the new
package from inside `predator/` — same import string, different module
depending on cwd. **Decision: the integrated core is `predator/core/`
(package `core`).** The delivery's internal relative imports
(`from .config import ...`) work unchanged under any package name; v1 flat
modules are untouched; `run_paper.py` → `predator/run_core_paper.py`
(imports `predator.*` → `core.*`); tests → `predator/tests/test_claude_core.py`
(renamed — v1 already owns `test_core.py`).

**Independent re-verification (this stage, clean venv, NOT taken on trust):**
- `incoming/stage1-claude/tests/`: **7/7 pass, 0.05 s**.
- `run_paper.py` reproduced EXACTLY (parent's numbers confirmed):
  train (seed 1, 40k ticks) 5 trades, win 0.20, net **-22.29 $**;
  test frozen (seed 2) 2614 trades, win 0.756, PF 2.95, net **+9302.87 $**;
  control (signal=0) 7 trades, win 0.14, net **-32.16 $**.
  The test +9302 $ is compounding at 3x leverage on a PLANTED edge in
  synthetic data — plumbing proof only, nothing about real markets.
  The control (near-zero trades on noise) is the most meaningful result.
- Secrets grep: clean (only `os.environ.get("TELEGRAM_BOT_TOKEN")`,
  never hardcoded). No network/subprocess/eval code; stdlib-only imports.
- **Full suite after integration: 53 passed** (repo root, audit venv,
  73.79 s) — 46 pre-existing (test_core 15 + test_data_layer 21 +
  test_engine 10) + 7 ported. From inside `predator/`: TBD (recorded below).

### 2.1–2.5 Continuation (on top of the integrated core) — IN PROGRESS
- Persistence via the Stage 1 state store (audit F-03), warm-up fix,
  calibration (audit F-04, raw-only Platt), wiring to the Stage 1 data
  layer / replay, experimental models with OOS evidence — see below.

## Stages (in order — each: implement, test, fix, document, integrate, report)

1. **Data layer (Part 6)** — DONE (28 Nov 2026, see above).
2. **LPI engine (Part 3)** — latent-pressure features + online-logit baseline comparison; original models only with hypothesis + OOS evidence.
3. **Prediction engine (Part 7)** — multi-horizon probabilistic forecasts + calibration monitoring.
4. **Agents (Part 4)** — RADAR, HUNTER, FLOW, LIQUIDITY, QUANT, MACRO, MEMORY, PREDICTOR, EXECUTION, ARBITER, SURVIVOR (quant modules, async, structured messages).
5. **Opportunity discovery + evaluation (Part 5)** — detection layer + evaluation layer (prob, expectancy, excursions, costs, uncertainty).
6. **ARBITER + SURVIVOR (Part 8)** — BUY/SELL/WAIT/REJECT; SURVIVOR veto absolute, never bypassed.
7. **Execution engine (Part 9)** — realistic paper fills: queue, partial fills, slippage, impact, latency, funding.
8. **Paper trading (Part 10)** — PAPER only, ledger, equity/drawdown; state persisted across 6 h relays.
9. **Learning from losses (Part 11)** — error analysis, model monitoring, no auto size-up after losses.
10. **Backtesting (Part 12)** — event-driven replay, walk-forward, OOS, Monte Carlo, ablation, sensitivity, leakage/lookahead guards.
11. **Prop-firm adapter (Part 13)** — configurable risk rules.
12. **Telegram (Part 14)** — full command list, real data, audit logs, rate limiting, confirmations.
13. **Hardening + docs (Parts 15, 18)** — tests green, install instructions, launch command, architecture docs.

## State / continuation

- If interrupted: this file + `predator/MISSION.md` + branch `predator-v2` are the whole state. Resume at the first stage marked not-DONE above.
- Never merge to `main` without green tests + parent approval. Never touch the live v1 chain.
- No fabricated results anywhere. Every performance claim cites a test/backtest run.
