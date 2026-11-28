# PROJECT PREDATOR — DEVELOPMENT STATUS

Branch: `predator-v2` (base: `e8160e1`, main at mission start). Live v1 untouched on `main`.
Mission file: `predator/MISSION.md` (18 parts + hard infra constraints).
Last update: 28 Nov 2026 ~17:30 CET — Stage 2 DONE (Claude core integrated + LPI v1).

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
  test_engine 10) + 7 ported. (Not run from inside `predator/` at that
  checkpoint; both invocations were verified at the end of Stage 2 —
  68/68 — see §2.5.)

### 2.1–2.5 Continuation (on top of the integrated core) — DONE (28 Nov 2026)

**2.1 Warm-up fix — DONE.** Root cause MEASURED, not assumed: the model
learns fast (first p≥0.55 at tick 61; p range 0.08–0.88 by tick 500). The
5-trade train run died because the Survivor daily-loss latch fired at tick
127 (equity $969.96 < 3% limit) and the v0 backtest never simulated a new
day — the halt stayed latched for the remaining 39,873 ticks. Fixes:
(1) warm-up gate `LPI.warmed_up` (500 matured labels) — `backtest.run`
observes only until it opens; (2) learning-rate schedule (0.10 → 0.02,
tau 300); (3) `Survivor.new_day` clears daily-loss halts (max-drawdown
stays latched); (4) backtest day rollover (`day_ticks=20000`); (5)
`Survivor.check` reason priority — max drawdown dominates and is never
downgraded to "daily loss" (v0 overwrote the reason, so a combined halt
could be cleared at the day boundary — found by the Stage 2 test);
(6) EWZ scale-relative init (first observation sets the mean/variance
scale — fixed a 1e-4 cross-scale prediction drift in the first ~100
ticks; now ~6e-12). Result (synthetic, `run_core_paper.py`): train
5 trades/-$22.29 → **2656 trades/+$8838.92**, first trade at ts 542
(gate); test frozen 2594 trades/+$9505.43; control 35 trades/-$64.84
(still near-zero vs 40k ticks — no edge invented on noise).

**2.2 Calibration (audit F-04) — DONE.** `core/calibration.py`: Platt
scaling trained ONLY on raw outputs (pending stores `raw_p` at forecast
time; buffer entries version-stamped; 70/30 held-out acceptance).
OOS (synthetic ablation): `skill_cal` beats `skill_raw` by ~+0.04 in all
4 configs. Two latent bugs found while porting: (a) the refit trigger
used `len(buf) % 100` — once the capped deque fills, refit runs on EVERY
label (ablation went from >120 s to ~26 s after fixing to a monotonic
counter; **v1's Platt has the same bug** — recorded in AUDIT.md §8,
not fixed in v1 files); (b) frozen models kept training their calibrator
on test labels — frozen now means frozen everywhere.

**2.3 Persistence (audit F-03) — DONE.** `core/persistence.py` via the
Stage 1 state store: `core_lpi_<name>` v1 JSON (logit weights/bias/lr
schedule, both EWZ normalizers, Platt incl. raw buffer, Hawkes/CUSUM
state, `n_learned`, rolling mids/flows windows). Saved periodically +
on shutdown (`backtest.run(store=..., save_every_ticks=...)`), loaded on
startup. PROVEN by test: train → save → fresh LPI → load → identical
predictions on the same continuation ticks (exact equality). Pending
queue + `resolved` deque are transient by design (documented; bounded by
`horizon` ticks). The round-trip test caught a real gap first (rolling
windows were missing from the state) — fixed before green.

**2.4 Live-feed wiring — DONE.** `core/live_feed.py`: Stage 1 typed
events → per-second core Ticks (perps book preferred, Vision spot
fallback; trades → USD-notional 1s buckets; Funding/OI/Liquidation/
Kline counted in `ignored_by_kind`, not silently dropped).
`core/recorded.py`: `run_recorded` over Stage 1 deterministic replay
files, one LPI per symbol. Tested incl. causality (emitted ticks are
immutable) + determinism. No real recorded data exists yet — exercised
on synthetic JSONL recordings; first real recording run is Stage 8.

**2.5 Experimental models (max two, OOS evidence) — DONE.** Ablation
`core/ablation.py` (train seed 1 / test seed 2, 40k ticks each, frozen,
SYNTHETIC planted edge; OOS scores on the last 5000 resolved labels):
base skill_cal **+0.1185**, +hawkes **+0.1334** (margin +0.0149 >
pre-set 0.01 bar → **KEEP**, default ON), +cusum **+0.1238** (margin
+0.0053 → **REJECT**, default OFF), +both +0.1422 (cusum incremental
over +hawkes +0.0088 → still REJECT). Control (frozen model on
signal=0 data): skill_cal −0.13…−0.16 — no edge invented on noise
(negative = the confident model loses to the base rate where there is
no signal, the correct signature). Full table: `predator/AUDIT.md` §8.

### Stage 2 — DONE (28 Nov 2026) — with explicit deferrals
- Genuinely complete: integration (layout decision recorded), warm-up
  fix, raw-only calibration, learned-state persistence (proven by test),
  live-feed/recorded wiring, 2 experimental models with OOS keep/reject.
- **Deferred to Stage 3 (NOT silently dropped):** HMM regime (v1
  `intelligence/regime_detection.py` untouched — non-blocking refit +
  state-store persistence is Stage 3 work, which owns the regime model);
  forced-flow priors (audit F-05 — the v1 `ForcedFlowModel` is untouched;
  validation belongs to Stage 3 when the prediction engine is rewritten
  on the core); multi-horizon forecasts (core has one horizon, 30 ticks).
- **Stage 3 prerequisites (now satisfied):** persisted LPI state exists
  and is tested; calibrated probabilities exist; the core consumes typed
  events; the ablation harness exists for future models.
- **Final suite (Stage 2 complete): 68 passed from the repo root
  (252.82 s) AND 68 passed from inside `predator/` (317.45 s)** — audit
  venv, 28 Nov 2026. Breakdown: test_core 15 + test_data_layer 21 +
  test_engine 10 + test_claude_core 7 + test_lpi_stage2 15 = 68. (Suite
  time grew from ~74 s: the n=20000 ablation test is the main addition;
  wall time is VM-throttle-inflated on this 1.5-CPU box.)

## Stages (in order — each: implement, test, fix, document, integrate, report)

1. **Data layer (Part 6)** — DONE (28 Nov 2026, see above).
2. **LPI engine (Part 3)** — DONE (28 Nov 2026, see above — Claude core integrated + warm-up, calibration, persistence, live-feed wiring, 2 experimental models with OOS evidence; HMM / forced-flow / multi-horizon deferred to Stage 3).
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
