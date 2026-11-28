# PROJECT PREDATOR — DEVELOPMENT STATUS

Branch: `predator-v2` (base: `e8160e1`, main at mission start). Live v1 untouched on `main`.
Mission file: `predator/MISSION.md` (18 parts + hard infra constraints).
Last update: 28 Nov 2026 ~21:00 CET — Stage 13 DONE (hardening + docs, 350/350 green).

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

## Stage 3 — Prediction engine (Part 7) — DONE (28 Nov 2026)

### 3a. Multi-horizon forecasting — DONE
- `predator/core/horizons.py`: `MultiHorizonLPI` — one online-logit head
  per horizon per symbol (30 / 300 / 900 / 3600 ticks), sharing the LPI v1
  feature layer (+ Hawkes, kept by Stage 2) and, when enabled, the perps
  layer. Each head trains ONLY on labels matured at ITS horizon (one
  pending queue per head — the Stage 2 no-lookahead discipline).
- `Prediction` carries all Part 7 fields: direction, calibrated p_up
  (rounded to 3 decimals — no false precision), confidence interval
  (normal approx on the OVERLAP-ADJUSTED effective n — honest width),
  expected move (signed (2p-1) × EWMA of realized |move| at that horizon),
  horizon, invalidating conditions, supporting evidence (top-3 |w·x|
  contributions with weights + regime), model disagreement (max-min p_up
  across heads this tick), uncertainty (CI half-width).
- Graceful degradation: unwarmed heads and demoted/untrusted heads are
  observe-only; `tradeable(pred)` is the single gate (warmed + live +
  monitor-trusted). Default is UNTRUSTED until proven (a long horizon
  cannot be judged yet — see 3b).
- Per-horizon head configuration (MEASURED, not assumed — see AUDIT.md
  §9): very_short uses a FLAT low LR (0.005) with L2 0.01 — the Stage 2
  schedule (0.10 warm → 0.02) is too hot even at h=30 (measured OOS
  calibrated skill +0.222 with the Stage 2 schedule vs +0.271 with flat
  0.005 + L2 0.01; the standalone LPI keeps the Stage 2 defaults so
  AUDIT.md §8.4 stands as measured — the tuned values live only in this
  engine's per-head configuration); longer horizons use the weak-signal
  config (flat lr 0.002, L2 0.01, no learned intercept, slope-only
  Platt). The Stage 2 online logit does NOT transfer to long horizons
  unchanged: at lr 0.02 the h=300 OOS skill_raw is -0.52 (batch LR:
  +0.03); a frozen bias memorized from the train window's trend (-2.36)
  destroys OOS skill; a full Platt intercept fit on drifting base rates
  turns skill_cal -0.08 while skill_raw is +0.03.

### 3b. Calibration + monitoring — DONE
- `predator/core/monitoring.py`: `CalibrationMonitor` per head — rolling
  Brier vs naive base-rate baseline, Brier skill, reliability buckets
  (10 bins), paired t-stat with overlap-adjusted effective n (v1 gate
  arithmetic), skill tracked per regime (regime-conditional calibration).
  Window scales with horizon (30×horizon labels — judging a 1 h head
  needs ~30 independent labels = 108k ticks of data; that is the honest
  timescale, not a bug).
- Automatic demotion to observe-only when rolling skill < -0.02 with
  n_eff ≥ 20; re-promotion needs skill > +0.02 (hysteresis) AND a
  500-label cooldown between transitions (without it the head flaps on
  overlapping labels — skill swung -0.18 → +0.16 between 100-label checks
  in the canonical run). Every transition is logged + recorded in
  `events` (never silent). `holm_trusted` applies Holm-Bonferroni across
  heads (audit F-10 — four horizons are four chances to pass a gate).
- Calibrator discipline extended (Stage 2 Platt, `core/calibration.py`):
  (1) the calibrator is fed ONLY after warm-up and its buffer is cleared
  at the warm-up crossing — pre-warmup outputs come from the untrained
  model and poison the fit (measured h=300: train-fitted (a=0.44, b=0.53)
  vs test-refit (a=0.97, b=0.00)); (2) slope-only Platt
  (`fit_intercept=False`) for long-horizon heads — the intercept absorbs
  the drifting base rate. Stage 2 h=30 numbers are unchanged by (1)
  (test skill_cal +0.2218 vs +0.2219 before).
- Trust gate: a head is tradeable only when warmed + not demoted +
  `trusted()` (rolling skill > 0.005, paired t ≥ 2, n_eff ≥ 20). Without
  it the multi_hour head was "live" with skill_cal -0.047 in the first
  canonical run — live by default is wrong.
- Persistence: all heads' weights + calibration params + monitors + perps
  state persist via the state store (`core_mh_<name>`) and reload
  identically — proven by the round-trip test (which caught a real gap:
  the perps liquidation buckets were not persisted, 0.478 vs 0.485 on the
  first continuation tick — fixed by persisting buckets pruned to 3600 s).

### 3c. HMM regime + forced-flow priors — DONE
- `predator/core/regime.py`: `RegimeEngine` wraps the v1 GaussianHMM
  (`intelligence/regime_detection.py` UNTOUCHED on this branch). Non-
  blocking refit: fits run in a single background thread on a snapshot
  copy; `update()` only appends + polls `future.done()` — measured: worst
  update latency < 0.5 s during a 2000×3 / 40-iter refit (v1 blocked
  0.83 s). Scheduled refits every `refit_every` new vectors (v1 froze
  forever after the first fit). Params + normalizer + filter state
  (alpha — without it a reload diverges) persist via the state store
  (`core_regime_<name>`, proven by round-trip test).
- Fallback: fit/step failures fall back to a documented
  volatility-transition detector (`VolTransitionDetector`, log-vol vs its
  EWMA, thresholds QUIET z<-0.5 / ACTIVE z<1.0 / STRESSED else) and the
  fallback is recorded in `mode` (never silent). Regime feeds the
  prediction engine as context: carried into each prediction's evidence +
  invalidation conditions, and the monitor tracks skill per regime.
- Forced flow (F-05, closed with numbers — SYNTHETIC, see AUDIT.md §9):
  the v1 `ForcedFlowModel` scores NEGATIVE Brier skill on EVERY scenario
  (-0.17 cascade / -0.28 exhaustion / -0.34 none), including the cascade
  scenario aligned with its own priors, and its constant 0.3 confidence
  can never clear the 0.40 trade gate → **REJECTED as a standalone
  trigger**. Replaced by `PerpsPrior` (`core/forced_flow.py`): an online
  logit on the same inputs (perps + flow context) plus two interaction
  features encoding the mechanism (burst × selling / burst × buying —
  a plain linear model cannot express an AND: batch LR +0.011 of a +0.056
  Bayes edge without them), weights learned from matured labels, flat
  lr 0.005. OOS skill_cal: cascade +0.0106 (clears the 0.01 bar),
  exhaustion +0.0069 (below the bar), none -0.0001 (no edge invented).
  Shipped as a context signal, NOT a standalone trigger.

### 3d. Features from perps data — DONE (decision: see AUDIT.md §9)
- `predator/core/perps.py`: `PerpsState` + `PerpsFeed` — Funding /
  OpenInterest / Liquidation / MarkPrice / BookUpdate (canned typed
  events in tests; OKX is the perps source, Stage 1 adapters) into four
  z-scored features [funding_z, oi_chg, liq_flow, divergence] with stated
  hypotheses. Two bugs found by the ablation and fixed: (1) EWZ
  scale-relative init underestimates the variance 100× when variation >>
  level (funding levels at 1e-4, varies by 1e-3) — early z-scores exploded
  to ±10-50 and destroyed the very_short head (+0.22 → -0.04); fixed with
  prior variance scales (`EWZ(v0=...)`) + clipping to [-5, 5];
  (2) liquidation buckets not persisted (see 3b).
- `synthetic_with_perps` (`core/replay.py`): the same hidden pressure
  process drives the perps observables, so the features are predictive
  (control `perps_signal=0` makes them pure noise).
- Keep/reject (canonical run 3, SYNTHETIC, n=20000, train seed 1 / test
  seed 2, base vs +perps calibrated OOS skill): **REJECTED, default OFF**
  — the perps features LOSE calibrated skill at every horizon where the
  base head has any edge: very_short +0.2030 vs base +0.2707 (-0.068),
  short -0.1033 vs +0.0267 (-0.130); intraday -0.1947 vs -0.2035 (both
  deeply negative) and multi_hour -0.0411 vs -0.0462 (both negative).
  The features themselves are genuinely predictive — batch logistic
  regression on the same pairs gains +0.07 (test skill +0.226 → +0.297)
  and every feature correlates |0.34|–|0.49| with the h=30 label — but
  they are also highly intercorrelated (funding/divergence -0.93,
  funding/liq +0.81) and the ONLINE learner cannot exploit 9 collinear
  features: even with the learner retuned for collinearity (flat
  lr 0.005, L2 0.01) it plateaus at +0.21 while the 5-feature base head
  reaches +0.27, and at h=300 the perps head stays at -0.103 with L2
  0.01. Code kept (`core/perps.py`, `use_perps=False` default) for a
  Stage 10 re-test on real data, exactly like Stage 2's CUSUM. Stage 10
  open item: an online learner that handles collinear features (weight
  averaging / decorrelation / periodic batch refit) — or batch-refit
  heads — before the perps features can ship.

### 3e. Tests — DONE
- New `predator/tests/test_prediction_stage3.py`: 19 tests — per-horizon
  label maturity / no-lookahead, warm-up gate per horizon, prediction
  object completeness, disagreement spread, per-horizon calibration
  (raw-only, incl. the h=300 weak-signal case), monitor demotion +
  re-promotion + effective-n gating + Holm, multi-horizon + regime
  persistence round-trips (exact predictions), HMM non-blocking refit
  (timing-asserted) + fallback, forced-flow decision evidence,
  perps-feed on canned events + perps OOS harness, EWZ v0, perps-feature
  plumbing. All 19 pass.
- Full suite: **87 passed, 0 failed** from the repo root
  (`/tmp/pred-stage3-venv/bin/python -m pytest predator/tests/`,
  283.78 s) AND **87 passed, 0 failed** from inside `predator/`
  (`python -m pytest tests/`, 100.85 s) — 68 Stage 1–2 tests + 19 new
  Stage 3 tests. No Stage 2 regressions (the round-trip test caught a
  second real persistence gap after the LR retune — the monitor's cached
  trust verdict was not persisted, so a reloaded engine's prediction
  STATUS diverged on the first continuation tick; fixed by persisting
  the trust cache).

### Stage 3 — what remains / deferred
- The intraday (900) and multi-hour (3600) heads found NO usable edge on
  synthetic data (see AUDIT.md §9) — they exist, are monitored, and stay
  observe-only until real data says otherwise (Stage 10 re-test). This is
  a property of the synthetic generator (the pressure process mean-reverts
  with a ~23-tick half-life while the label integrates 900+ ticks of
  noise), not proof that real long-horizon edges do not exist.
- The monitor's rolling skill on overlapping labels is noisy by
  construction; the cooldown + hysteresis tame the flapping but a longer
  window or a proper sequential test is Stage 10 work.
- Perps features REJECTED (see 3d) — the online learner cannot exploit
  9 collinear features; Stage 10 re-test needs a collinearity-capable
  learner (averaging / decorrelation / batch refit) and real data.
- Real-data confirmation of every Stage 3 keep (Hawkes re-confirmation
  from Stage 2, PerpsPrior) is Stage 10 work — no real recorded data
  exists yet.
- `run_core_paper.py` / `run_recorded` still run the single-horizon LPI;
  wiring the multi-horizon engine + regime into the paper runtime is
  Stage 8 work (the engine is the library; the runtime integration is a
  later stage).

## Stage 4 — Agents (Part 4) — DONE (28 Nov 2026)

### 4a. Agent framework — DONE
- `predator/core/agents/` (decision recorded in `core/agents/__init__.py`
  and AUDIT.md §10: inside `core/` because the agents wrap the core
  decision path and share its imports; a top-level `predator/agents/`
  would repeat the Stage 2 shadowing trap).
- `messages.py`: frozen `AgentMessage` (sender, topic, payload dict,
  event-time ts, correlation id, message id) + 17-topic vocabulary;
  unknown topic / bad payload refused at construction.
- `bus.py`: bounded pub/sub (default 1000/queue); full-queue publishes
  DROP and count, never block the publisher.
- `base.py`: `Agent` — `topics`, async `on_message` / `tick` /
  `start` / `stop`, latency + error counters in `health()`.
- `orchestrator.py`: concurrent delivery with per-agent timeouts (a slow
  agent is counted and dropped, never blocks the loop — timing-asserted
  in tests); `step(tick)` pumps to quiescence (25 rounds max);
  `run()` is the long-lived loop for the Stage 8 runtime.
- `system.py`: `build_system()` wires all 11 agents onto one bus.

### 4b. The 11 agents — DONE
- RADAR: core Ticks + Stage 1 typed events in; `market.snapshot` +
  `market.feed_health` out (per-feed `data_ok`, staleness on event time).
- HUNTER: 2 detection types working end to end — `liquidity_imbalance`
  and `aggressive_flow_acceleration`; typed candidates with raw score
  (NOT a probability), never a decision. Full Part 5 taxonomy is Stage 5.
- FLOW: OFI, buy/sell intensity, Hawkes excitation (Stage 2 `HawkesFlow`).
- LIQUIDITY: depth, imbalance, spread, top-share, replenishment and a
  labeled `depth_delta_proxy` (true cancels need per-order events — Stage 5).
- QUANT: owns the Stage 3 multi-horizon engine + monitors + HMM regime;
  emits full prediction objects + skill table + regime state.
- MACRO: pluggable provider interface; `NoOpMacroProvider` (explicit
  "no macro data") + `FileMacroProvider` (events JSONL only). No real
  calendar feed yet — later integration, never fabricated events.
- MEMORY: SQLite `state/predator/memory.db`; feature-vector snapshots +
  outcomes resolved only from later prices; k-NN recall + base rate
  (None when unknown, never 0.5). Linear scan (index is Stage 10 work).
- PREDICTOR: selects the tradeable horizon (`tradeable()` re-checked on
  the forecast payload) and emits one consensus; never steps a model.
- EXECUTION: wraps `core/execution.py`; accepts ONLY `order.approved`
  with `survivor_approved: True`; fills on the NEXT tick's book.
- ARBITER: v0 `decide()` upgraded to BUY / SELL / WAIT / REJECT from
  consensus + opportunity + net edge (fees + spread) + regime + memory +
  macro; every decision carries its reasons.
- SURVIVOR: wraps `core/survivor.py` with ABSOLUTE veto; risk state
  (equity, peak, day-start, halted, reason) persisted to the state store
  as `core_survivor_<name>` — audit F-02 CLOSED on this path (proven by
  the restart test). Day rollover on event time (F-06 not repeated).

### 4c. Tests — DONE
- New `predator/tests/test_agents_stage4.py`: 18 tests (see AUDIT.md §10.5).
- Full suite: **105 passed, 0 failed** from the repo root
  (`/tmp/pred-stage3-venv/bin/python -m pytest predator/tests/`, 99.38 s)
  AND **105 passed, 0 failed** from inside `predator/`
  (`python -m pytest tests/`, 100.63 s) — 87 Stage 1–3 + 18 new Stage 4.
  No regressions. All results synthetic where market data is involved.

### Stage 4 — what remains / deferred
- `run_core_paper.py` / `run_recorded` still run the single-horizon LPI;
  wiring the agent system into the paper runtime is Stage 8 work
  (`build_system` + `Orchestrator.run` is the harness for it).
- MACRO real calendar feed (provider interface shipped; NoOp + file only).
- HUNTER full Part 5 taxonomy; LIQUIDITY true cancel tracking — Stage 5.
- MEMORY linear-scan retrieval; index past ~100k rows — Stage 10.

### Stage 5 prerequisites (now satisfied)
- All 11 agents exist with typed interfaces and a tested veto path.
- HUNTER emits typed candidates; ARBITER consumes them — Stage 5 adds
  the detection taxonomy + the per-opportunity evaluation layer
  (directional probability, expectancy, excursions, time-to-target,
  invalidation probability, costs, uncertainty) on top of these messages.

## Stage 5 — Opportunity discovery + evaluation (Part 5) — DONE (28 Nov 2026)

### 5a. Detection layer — full Part 5 taxonomy — DONE
- `predator/core/agents/detectors.py`: `DetectorEngine` (pure, no bus/IO)
  with all 14 Part 5 types — liquidity imbalances, absorption, aggressive
  flow acceleration, liquidation cascades, unusual OI changes, funding
  dislocations, spot/perp divergences, cross-exchange inefficiencies,
  volatility transitions, order-book anomalies, statistical deviations,
  momentum exhaustion, short-term dislocations, emerging regime changes.
  Each detector states definition + thresholds + inputs in `DETECTOR_SPECS`;
  `status(symbol)` reports per-type availability with the reason.
- HUNTER rewritten as a thin bus wrapper around the engine (Stage 4's two
  types still fire identically; 10-tick cooldown per type/symbol so a
  persistent condition emits one candidate, not one per tick).
- RADAR now carries the perps summary (OKX funding/OI/liquidation/mark
  z-scores + raws + which kinds have been seen) and the per-venue mid map
  in every snapshot payload; perps events route through `PerpsFeed`
  (`PerpsState.liq_notional()` / `divergence_bps()` added).
- Evidence (SYNTHETIC, `/tmp/measure_stage5.py`, 20 randomized trials per
  detector per arm): **every detector planted 20/20, noise 0/20** — see
  `predator/AUDIT.md` §11.1. KEEP = "fires on its planted signature, silent
  on the paired control, on synthetic data" — NOT evidence of a real-market
  edge (Stage 10 re-test on real recordings).
- One real bug found by the measurement run and fixed: the divergence
  detector picked its direction from the z-score even when the raw-bps leg
  fired (a −25 bps divergence with z +0.5 was hinted UP); direction now
  follows the leg that fired.
- Detectors unavailable by input (listed by `status()`, system keeps
  running): liquidation cascade / OI / funding / divergence until the first
  OKX event of that kind (Bybit has no liquidation WS topic for linear
  contracts; Bybit OI has no public WS topic and its REST is 403'd);
  cross-exchange until ≥2 venues live; regime change until a regime state
  arrives; vol/stat-dev/dislocation until 80/60/30 ticks of history.
- **LIQUIDITY true cancel tracking — CLOSED AS A LIMITATION:** Stage 1
  typed events carry L2 book updates, NOT individual order add/cancel
  messages, and no public OKX/Bybit WS topic exposes per-order add/cancel
  events. A true per-order cancel count is NOT measurable from the
  available data. The honest approximation is `depth_delta_proxy` /
  `cancel_proxy` (net depth change minus traded volume — LIQUIDITY now
  emits `cancel_proxy`; labelled a proxy everywhere), used by
  `order_book_anomaly` as one of three legs. No number pretends to be a
  measured cancel count.

### 5b. Evaluation layer — DONE
- 12th agent EVALUATOR (`predator/core/agents/evaluator.py`, topic
  `opportunity.evaluated`); pure logic in `predator/core/agents/evaluation.py`
  (`Evaluator` / `OutcomeStore` / `reliability` / `execution_cost_bps`).
  ARBITER consumes evaluated candidates and re-decides when one lands on a
  tick it has a consensus for; the evaluation gate (calibrated p < 0.55 or
  expected net return < 1 bp) downgrades BUY/SELL to WAIT, never creates a
  trade the v0 edge did not support; with no evaluation the v0 path is
  unchanged.
- Directional probability = PREDICTOR consensus calibrated p_up, oriented
  to the hint (0.9 UP / 0.1 DOWN at p_up 0.9); no tradeable consensus →
  `None` + reason, never an invented 0.5. Raw detection score is never a
  probability (test asserts p == 0.9 while raw score is 0.8).
- Expected return `p*TP − (1−p)*SL − costs`: worked example p 0.9, TP 40,
  SL 25, cost 10.0 bps → **+23.5 bps**; risk/reward 1.6. Costs = round-trip
  taker fees (8 bps) + walk-the-book slippage vs the execution model
  (verified: 0.5 @ 100.01 vs mid 100.00 → cost 10.0 bps); no-book fallback
  is fees + spread, flagged.
- MAE/MFE/time-to-target/invalidation from MEASURED outcomes only
  (`OutcomeStore`, resolved from later prices; verified on known synthetic
  paths incl. target hit at tick 12 and stop-hit invalidation). Summary
  quotes empirical means only at ≥20 resolved outcomes; below that every
  excursion field is `None` with `insufficient_history: True` — the honest
  state of the system, which has no real recorded outcomes yet.
- Calibration (SYNTHETIC, known base rates, seed 11, n=2000, stated p in
  {0.6,0.7,0.8,0.9}): **max bucket deviation 0.013**, Brier skill vs 0.5
  baseline **+0.312**; Platt recalibrator after the same 2000 outcomes is
  at version 8 (a=1.131, b=−0.128) and maps 0.7 → 0.6964. See AUDIT.md §11.2.

### 5c. Tests — DONE
- New `predator/tests/test_opportunity_stage5.py`: 27 tests — all 14
  detection types planted + noise, availability/missing-input degradation,
  RADAR perps/venues payload, cancel-proxy labelling, cost vs walk-book,
  evaluation arithmetic (UP/DOWN/no-consensus), OutcomeStore MAE/MFE/
  time-to-target/invalidation, 20-outcome summary gating, calibration
  curve + Platt path, 3 end-to-end tests (planted edge → BUY → fill;
  noise → WAIT; planted edge + SURVIVOR halt → veto, zero fills).
- One Stage 4 test updated, not weakened: the agent-conformance test now
  expects 12 agents (EVALUATOR joined).
- Full suite: **132 passed from the repo root (99.11 s) AND 132 passed
  from inside `predator/` (99.83 s)** — `/tmp/pred-stage3-venv`
  (pytest 9.2.0), 28 Nov 2026. Breakdown: 105 Stage 1–4 + 27 new Stage 5.
  No regressions.

### Stage 5 — what remains / deferred
- No detector is proven predictive of real prices — all 14 keeps are
  synthetic-signature keeps. Real-market validation (fire rates, false
  positives, and whether any detection type actually precedes a move) is
  Stage 10 work on real recordings, which do not exist yet.
- MAE/MFE/time-to-target/invalidation are `insufficient_history` until
  ≥20 resolved outcomes accumulate — the evaluator will quote empirical
  values only once the Stage 8 paper runtime has produced them.
- The Platt recalibrator for candidates is fitted (v8 on synthetic
  outcomes in the test) but the production evaluator starts unfitted
  (version 0, identity) until real candidate outcomes accumulate.
- True per-order cancel tracking remains impossible from the available
  public feeds (see 5a limitation) — the only honest upgrade would be a
  venue feed that exposes individual order events, which no public
  OKX/Bybit WS topic does for these instruments.

### Stage 6 prerequisites (now satisfied)
- HUNTER emits the full Part 5 taxonomy; EVALUATOR evaluates every
  candidate on the bus; ARBITER gates on evaluated probability/return.
- SURVIVOR veto re-proven end to end after the Stage 5 wiring (planted
  edge + halted SURVIVOR → veto, zero approvals, zero fills).

## Stage 6 — ARBITER + SURVIVOR (Part 8) — DONE (28 Nov 2026)

### 6a. ARBITER — full decision engine — DONE
- `predator/core/agents/decision.py`: pure `decide_full` — BUY / SELL /
  WAIT / REJECT from consensus (+ per-horizon trust from the QUANT
  monitor: `trusted` + per-regime skill) + HUNTER candidate + EVALUATOR
  evaluation (calibrated p, expected return net of costs) + v0 edge
  fallback when no evaluation exists + book feasibility (walk-the-book
  for the intended size) + regime + horizon disagreement + MEMORY base
  rate + portfolio exposure. Every decision carries action, intended
  size (or None when deferred to SURVIVOR), ordered auditable reasons,
  the evaluation + prediction snapshot it was based on (replayable),
  the feasibility check and `missing_inputs`.
- WAIT vs REJECT: WAIT = conditions may improve (no consensus,
  unevaluated candidate, untrusted head, horizons disagree, edge below
  minimum, book unseen); REJECT = dead (STRESSED, macro, contradicting
  memory, NEGATIVE net expectancy, unfillable, slippage over limit,
  already positioned, exposure cap reached). Split from Stage 5: an
  expected return in [0, 1) bp still WAITs, a negative one REJECTs.
- No silent defaults: every missing input is named in `reasons` and
  listed in `missing_inputs`; a missing input required for the path
  being decided degrades to WAIT. The consensus-only v0 path keeps its
  Stage 4 contract (BUY on a clearing v0 edge) with unchecked items
  (book, equity/positions) named, not silently assumed — SURVIVOR
  still sizes, checks exposure and holds the veto. Full decision
  matrix: `predator/AUDIT.md` §12.1 (28 committed tests).
- Two real findings from the Stage 5 regression run (both fixed without
  touching an existing test): (1) feasibility needs a fill fraction,
  not a full fill — `Config.min_fill_fraction = 0.5` (a partial fill is
  a modeled execution outcome; below half the size is unfillable);
  (2) a same-tick re-decision (evaluation landing after the first
  decision) must not see the position that first decision opened as
  "already positioned" — the agent passes only positions opened on
  earlier ticks.
- `ArbiterAgent` now subscribes to snapshot / equity / fill / monitor /
  regime in addition to its Stage 4/5 topics, and emits the full
  decision (incl. `tp_bps`/`sl_bps`/`intended_size` for SURVIVOR).

### 6b. SURVIVOR — complete independent risk control — DONE
- `predator/core/survivor.py` extended (pure): `check_order` — the
  single enforcement entry point (halted? daily/drawdown? sizing with
  all caps; approved qty never exceeds the ARBITER's intended size);
  positions tracked from fills; exposure limits (per-symbol 60% /
  total 150% / correlation-adjusted 100% of equity, `Config`); leverage
  cap inside the sizing; emergency halts — drawdown, daily loss, feed
  outage (`note_feed`: down AND stale > 60 s), repeated errors
  (`note_error`: 5 consecutive, `note_ok` resets), manual halt; the
  un-halt path is MANUAL RESUME ONLY (`manual_resume`, typed + logged
  in `halt_history`, re-anchors day-start — peak re-anchored by the
  agent — audit F-07 closed); `new_day` still clears ONLY daily loss.
- `SurvivorAgent`: `risk.control` topic (`{"command": "halt"|"resume",
  "actor": ..., "reason": ...}` — the typed interface Telegram
  /shutdown + /resume will use in Stage 12); feed-outage halts from
  RADAR `market.feed_health`; eager halt check on every equity update
  (a drawdown trips even with no decision pending); `risk.halt`
  emitted on every halt/resume transition; `record_error`/`record_ok`
  for the Stage 8 runtime to wire failures in.
- Veto re-proven on every path (see AUDIT.md §12.6): forged approvals,
  decision straight at EXECUTION, ARBITER cannot approve, all five
  halt reasons, correlation-blocked decisions, halt across restart and
  across a day boundary, approval after manual resume.
- Persistence v2 (`core_survivor_<name>`): equity, peak, day-start,
  halt, reason, POSITIONS, error count, correlation matrix + source,
  halt/resume history — saved on every halt/resume transition, every
  fill and on `save()`; v1 rows load with defaults for the new fields;
  corrupt rows start fresh, never crash. Proven: daily-loss halt + ETH
  position + 2 errors survive a fresh agent and still veto.

### 6c. Sizing + correlation — DONE
- `predator/core/sizing.py` (pure, unit-tested with known numbers):
  risk_amount = equity × risk_per_trade; qty = risk_amount / stop_dist,
  capped by leverage, per-symbol, total and correlation-adjusted
  exposure; every binding cap named in order. Worked example: equity
  1000, price 100, SL 25 bps → qty_risk 20.0, leverage cap 30,
  per-symbol cap 60% → intended 6.0 (notional $600).
- `predator/core/correlation.py`: `CorrelationMatrix.from_returns`
  measures Pearson correlations (≥30 overlapping observations per
  pair, else the default for that pair, listed in `unmeasured_pairs`);
  until measured data exists every BTC/ETH/SOL pair is assumed at
  **0.85 — ASSUMED, not measured**, labelled everywhere, chosen at the
  conservative end of published 2023-2025 ranges; negative
  correlations never offset risk. No real recorded data exists yet —
  the default must be replaced by measured values from recorded data
  (Stage 8/10).

### 6d. Tests — DONE
- New `predator/tests/test_arbiter_survivor_stage6.py`: 62 tests —
  decision matrix, sizing math, correlation, pure SURVIVOR, agent
  persistence (v2 + v1 compat), veto coverage for every approval path,
  missing-input degradation (agent-level), end-to-end planted edge →
  BUY → approve → fill and planted edge + halted → veto, zero fills.
- Full suite: **194 passed from the repo root (101.43 s) AND 194 passed
  from inside `predator/` (100.39 s)** — `/tmp/pred-stage3-venv`
  (pytest 9.2.0), 28 Nov 2026. Breakdown: 132 Stage 1–5 + 62 new
  Stage 6. No regressions, no existing test touched. Also 62/62 with
  hostile bracketed-IPv6 `no_proxy` set. All results synthetic where
  market data is involved.

### Stage 6 — what remains / deferred
- **Fill record carries the requested qty, not the filled qty**
  (`execution_agent.py`): the `order.fill` payload uses the pending qty
  while `PaperAccount` may have partially filled (5.0 of 6.0 on the
  thin tick-70 book). ARBITER/SURVIVOR track a slightly high notional
  (conservative direction, but inaccurate). Stage 7 owns fill accuracy.
- **The `order.approved` flag is the trust anchor on the bus**: a
  forged approval WITH `survivor_approved: True` is indistinguishable
  from a real one at EXECUTION. The guarantee is structural (only
  SURVIVOR emits approvals) plus the flag gate — same trust model as
  Stage 4, not a new hole. A signed-approval scheme is Stage 13 work
  if the threat model ever needs it.
- **Correlation default is assumed (0.85)**, not measured — replace
  with measured correlations from recorded data once the Stage 8
  runtime produces it.
- **Error counting is explicit** (`record_error`/`note_error`): the
  Stage 8 runtime must call it on feed/agent failures; the
  orchestrator does not yet wire agent error counters into SURVIVOR.
- **ARBITER's exposure view is advisory** (fills on the bus only);
  SURVIVOR enforces exposure authoritatively at approval.
- `run_core_paper.py` / `run_recorded` still run the single-horizon
  LPI; wiring the agent system (now with the full ARBITER + SURVIVOR)
  into the paper runtime is Stage 8 work.

### Stage 7 prerequisites (now satisfied)
- ARBITER emits a complete, replayable decision with an intended size
  and a feasibility verdict; SURVIVOR approves with a finalized qty
  and named caps — Stage 7 (execution) receives exactly what it needs
  and can model partial fills against the intended size.
- The feasibility rule (≥50% fill at ≤15 bps slippage) is the contract
  Stage 7's fill simulation must respect, not re-decide.
- The fill-qty record gap (§12.7) is Stage 7's first fix: the fill
  payload must carry the actually filled qty.

## Stage 7 — Execution engine (Part 9) — DONE (28 Nov 2026)

### 7a. Fill-record bug — FIXED (first, before anything else)
- `order.fill` records (ledger + bus + positions fed to SURVIVOR) now
  carry the FILLED qty (`qty` / `filled_qty`), with the requested qty
  kept separately (`requested_qty`) and `remaining_qty` reported.
  Proven by `test_fill_record_bug_regression_partial_fill_notional`:
  approved 6.0, thin book fills 5.0 @ avg 100.025 → record `qty 5.0 /
  requested 6.0 / PARTIALLY_FILLED`, SURVIVOR notional 500.125 (not
  600). Same assertion end to end (see 7d). Stage 6 §12.7 CLOSED.
- Supporting fixes: `Survivor.on_fill` ACCUMULATES repeated open fills
  for one symbol/side at the weighted-average entry (TWAP children,
  limit remainders) instead of overwriting; `ArbiterAgent` accumulates
  the notional the same way. Close fills now carry the EXIT price from
  the ledger (the old code reported the entry price).
- Two real bugs found by the new tests and fixed without weakening any
  test: zero-fill WORKING/CANCELLED records carried `kind: "open"` and
  counted as phantom fills (now `kind: "order"`); the IOC path emitted
  the partial fill twice (now one fill event, one bus message — the
  final status is decided before emitting). See AUDIT.md §13.6.

### 7b. Complete execution model — DONE
- New pure module `predator/core/execution_engine.py` (`Order` /
  `BookView` / `WorkingOrder` / `Fill` / `ExecutionEngine` /
  `FundingLedger` / `split_twap`) — no I/O, no bus, no network, no wall
  clock. Full spec with parameters + approximations: AUDIT.md §13.1.
- Order types: MARKET (walks the contra side) and LIMIT. A limit that
  is marketable on arrival crosses as TAKER (v1 semantics kept); a
  resting limit fills ONLY on a STRICT trade-through (ask < limit buy /
  bid > limit sell) as MAKER at the limit price — touch never fills.
  Taker fee 0.0004, maker fee 0.0002 (`Config`).
- Spread/slippage: signed slippage vs the mid of the book AT EXECUTION
  TIME, split into walk vs impact components; scale-free (same book
  shape at 2x prices gives the same bps).
- Queue priority: honest approximation — `queue_ahead` = depth on our
  side at-or-better than the limit when the order rests, consumed each
  tick by the opposing aggressive volume before we can fill; true
  per-order queue position is unmeasurable from public L2 data (Stage 5
  finding, same as cancels). `queue_ahead` is reported on every fill.
- Partial fills + TIF: GTC rests until filled (no expiry in this stage),
  IOC fills what it can on the arrival tick and cancels the rest, FOK
  fills everything or nothing (arrival-fillable gate). A market order's
  remainder after the book is exhausted is cancelled, never invented.
- Liquidity: a fill never exceeds the depth the book offers at the
  relevant levels, further capped by `max_participation` (1.0 default).
- Market impact: linear temporary impact `impact_bps = 10.0 *
  participation` (participation = filled / total depth offered on the
  side), charged to SUBSEQUENT fills in the same parent order's window
  (first fill pays the walk price only); passive fills add no impact;
  resets when the parent completes. Kappa 10 bps is a modelling choice,
  not a measured constant. Monotonicity measured (§13.4).
- Latency: order decided at tick t arrives at t + `latency_ticks` (1);
  the engine raises on a pre-arrival book, the agent gates on it.
  No-lookahead proven at engine + agent level (fills unchanged when
  later ticks change).
- Funding: `FundingLedger.accrue` charges open perps positions per
  interval from the OKX funding rate when supplied (`market.funding`
  topic, new in the vocabulary, + `apply_funding`); a `None` rate
  records `status: "unavailable"` and charges 0 — never invented.
  Payment = `side * qty * price * rate` (long pays a positive rate).
- TWAP splitter: `split_twap` (N equal slices, exact sum), one child
  market order per tick capped at 10% of the side's offered depth,
  unfilled child qty rolls forward. Measured on a SYNTHETIC ladder
  book: immediate 6.0 avg 100.459167 (45.92 bps) vs TWAP 4×1.5 avg
  100.029377 (2.94 bps) — ~43 bps cheaper, with impact accumulating
  monotonically across children (AUDIT.md §13.3). Caveat stated in the
  test and the audit: the paper book replenishes between ticks, so the
  saving would be smaller on a real book.

### 7c. Agent wiring — DONE
- `ExecutionAgent` rewritten around the engine (same veto gate — the
  single `order.approved` + `survivor_approved: True` entry point for
  EVERY new order type/path; forged limit and forged TWAP approvals
  rejected and counted, zero fills). Consumes `order.approved`
  (order_type / limit_price / tif / execution=twap / twap_slices;
  absent fields default to an immediate market order — the Stage 4/5/6
  contract) and emits `order.fill` (filled qty, avg price, fees,
  slippage, impact, remaining qty, status) + `account.equity`
  (now also carrying `funding_paid`). Position tracking in SURVIVOR
  consumes the corrected fill records (see 7a). `PaperAccount` gained
  `open_filled` / `add_to_position` (engine-computed fills; stops /
  targets set from the first fill's entry, never moved by later
  children); the backtest's `open`/`close` are untouched. New bus topic
  `market.funding` for the Stage 8 runtime to wire from OKX Funding
  events.

### 7d. Tests — DONE
- New `predator/tests/test_execution_stage7.py`: 29 tests — fill-bug
  regression, limit strict-crossing (touch ≠ fill, cross = fill),
  partial fills + GTC/IOC/FOK, queue priority, impact monotonicity,
  latency, funding (canned rate + unavailable), TWAP vs immediate cost
  (engine + agent), no-lookahead (engine + agent), funding via bus,
  close-fill price, veto for new paths, end-to-end ARBITER → SURVIVOR →
  partial fill → notional match.
- Full suite: **223 passed from the repo root (100.35 s) AND 223 passed
  from inside `predator/` (99.44 s)** — `/tmp/pred-stage3-venv`
  (pytest 9.2.0), 28 Nov 2026. Breakdown: 194 Stage 1–6 + 29 new
  Stage 7. No regressions, no existing test touched. Also 29/29 with
  hostile bracketed-IPv6 `no_proxy` set. All results synthetic where
  market data is involved.

### Stage 7 — what remains / deferred
- **GTC expiry — DONE in Stage 8** (`Config.gtc_ttl_s = 30.0`, v1 TTL;
  expiry checked before execution; expired orders cancel and never
  fill — AUDIT.md §14.4).
- **TWAP children are always market orders** — a limit parent with
  `execution: twap` is accepted as a plain limit (documented); a
  passive TWAP is not modeled.
- **The paper book replenishes between ticks** — TWAP savings are
  measured under that assumption (AUDIT.md §13.1).
- **Queue position stays an approximation**; **impact kappa (10 bps)
  is uncalibrated** — both need real fills / real data (Stage 10).
- **Funding accrues only on `market.funding` messages** — no funding
  timer in the agent yet; Stage 8 wired it from OKX Funding events
  in the runtime (AUDIT.md §14.5).
- **The `order.approved` flag remains the trust anchor** (Stage 6
  §12.7) — unchanged, extended to the new paths.
- `run_core_paper.py` / `run_recorded` still run the single-horizon
  LPI; the agent system (now with the full execution engine) is wired
  into the paper runtime via `run_paper_v2.py` (Stage 8).

### Stage 8 prerequisites (now satisfied)
- The execution engine is complete (market/limit, queue, partial
  fills, impact, latency, funding, TWAP) and wired through the agent
  bus with veto coverage intact; fill records are accurate.
- Stage 8 needs to: wire `build_system` + `Orchestrator.run` into the
  paper runtime (`run_core_paper.py` / a new runner), wire RADAR perps
  Funding events to `market.funding`, add GTC expiry, persist working
  orders + the paper ledger across 6 h relays (audit F-02/F-12 family),
  and start the live recorder (Stage 1) so Stage 10 has real data.

## Stage 8 — Paper trading runtime (Part 10) — DONE (28 Nov 2026)

One entry point, `predator/run_paper_v2.py` (PAPER only, refuses LIVE),
three modes: synthetic (deterministic generator), recorded-replay
(Stage 1 JSONL recordings, same order/timestamps), live-feed (Stage 1
DataLayer: OKX perps primary, Bybit WS secondary, Vision spot anchor;
operator-only, never in unit tests). `PaperRuntime`
(`predator/core/paper_runtime.py`) wires `build_system` +
`Orchestrator.run` and runs the full decision path every tick
(RADAR → FLOW/LIQUIDITY → QUANT/PREDICTOR multi-horizon + regime →
HUNTER → EVALUATOR → ARBITER → SURVIVOR → EXECUTION) with the complete
paper lifecycle (entries, exits, fees, slippage, funding, partial
fills, ledger, equity, drawdown). Single symbol for now (BTCUSDT
default); multi-symbol is a later extension.

### 8a. What is genuinely complete
- **Relay persistence, proven exact.** All decision-relevant state
  persists under `state/predator/` (`state.db` + `memory.db`, both
  gitignored — runtime state is never committed) as
  `core_<agent>_paper`: positions, working orders (incl. GTC), ledger,
  equity/drawdown/daily-loss budgets + halt state, learned state (logit
  weights, calibration params, skill pairs, HMM params, MEMORY
  patterns, EVALUATOR outcomes). Relay tests prove a relayed run
  equals an uninterrupted run EXACTLY (equity/cash/peak/drawdown/
  fees/funding/trades/fills/ledger/position/skill_table + direct MH,
  regime and HUNTER `state_dict()` equality): position relay
  86+44=130 ticks; working-order relay (GTC limit 6.0 @ 99.9 fills as
  maker at tick 90, same order id); halt+budgets relay (5 errors →
  halt survives, no approvals while halted, manual resume works);
  CLI relay (`--ticks 86` then `--ticks 44 --skip 86` vs `--ticks 130`:
  memory_rows 130=130, skill_table identical).
- **GTC expiry.** `Config.gtc_ttl_s = 30.0` (v1 TTL); checked before
  execution on each snapshot; expired orders cancel with a logged
  event and never fill (cancelled tick 101 for a ts-70 order;
  trade-through at 102 fills nothing; control fills at 85).
- **Funding wiring.** RADAR perps Funding events → `market.funding` →
  `FundingLedger.accrue` (rate 0.0001 on 5.0 @ 100.025 → 0.0500125
  charged; `None` rate → unavailable, 0 charged).
- **data_ok gating.** Feed down/stale forces dependent QUANT heads
  observe-only via `CalibrationMonitor.force_observe_only()` (same
  status the skill demotion uses); auto re-promotion suspended while
  forced; forced demotion reloads as forced.
- **Error counting.** Runtime polls agent errors every tick into
  `SurvivorAgent.record_error` (5 → emergency halt, tested incl.
  relay survival + `record_ok()` reset); live mode counts adapter
  down-transitions too.
- **Live recorder started.** Live mode writes raw events to the Stage 1
  raw store (`state/predator/raw/`); tested with canned adapters
  (20+ JSONL events). Real-data accumulation starts with the first
  live runtime run (Stage 10's input).
- **Bugs fixed en route** (AUDIT.md §14.6): MEMORY fsync-per-tick
  (1500 ticks: >281 s → 16.6 s after WAL + `synchronous=NORMAL`);
  report-after-stop crash; SURVIVOR `_day` not persisted (day-boundary
  relay bug); synthetic `--skip` stepping 0 ticks; LPI `resolved` +
  `pending` not persisted (skill table restarted at n=0 / n=60 vs 90).

### 8b. Tests — DONE
- New `predator/tests/test_paper_runtime_stage8.py`: 17 tests (PAPER
  guard, full lifecycle with independent ledger/equity recomputation,
  funding, synthetic clean run + skip regression, 3 relay proofs,
  GTC expiry ×2, data_ok gate, error-count halt, agent-errors feed,
  recorded determinism, live recorder with canned adapters,
  trust-timescale measurement).
- Full suite: **240 passed from the repo root (137.91 s) AND 240 passed
  from inside `predator/` (139.76 s)** — `/tmp/pred-stage3-venv`
  (pytest 9.2.0), 28 Nov 2026. Breakdown: 223 Stage 1–7 + 17 new
  Stage 8. No regressions, no existing test touched. All results
  synthetic where market data is involved.

### Stage 8 — what remains / deferred
- **Trust-gate re-tune on real data (Stage 9/10, the big one).** The
  real QUANT path essentially never trades on the synthetic edge: over
  20000 synthetic ticks the very_short monitor skill swings −0.10…
  +0.31 and `trusted()` flaps (True only at the tick-18000 checkpoint);
  the 1000-label rolling window caps n_eff ≤ 33.3 and bounds the
  t-stat. Lifecycle/relay tests therefore use the injected-consensus
  pattern (AUDIT.md §14.7). The gate is NOT weakened for tests.
- **No funding timer** (funding only on Funding events); **per-adapter
  → head `data_ok` mapping**; **multi-symbol runtime**; **MEMORY
  linear-scan index past ~100k rows** (per-tick cost grows with row
  count: ~4.7 ms/tick at 300 rows, ~11 ms/tick at 1500 rows — Stage 10).
- **ARBITER cannot yet request limit/TWAP execution** (`decide_full`
  emits no `order_type`; ExecutionAgent defaults to market — limit/TWAP
  only via direct `order.approved`, Stage 7 pattern).
- **Correlation default still assumed 0.85**, not measured; **impact
  kappa (10 bps) uncalibrated**; **queue position an approximation**.
- **No real recorded data yet** — everything is SYNTHETIC; the live
  recorder is wired but no live run against real exchanges was made in
  this stage (operator-only, Stage 9/10).

### Stage 9 prerequisites
- First live runtime run(s) to start accumulating real recordings
  (`state/predator/raw/`) — Stage 10's backtest input. The recorder,
  relay persistence and PAPER guard are all in place; the remaining
  work is operational (run live, watch the ledger, gather data), then
  the trust-gate re-tune on that real data (AUDIT.md §14.7) before any
  claim about live edge.
- `run_core_paper.py` / `run_recorded` still run the single-horizon
  LPI; they are superseded by `run_paper_v2.py` for v2 work (kept for
  the Stage 2/3 harness, not deleted).

## Stage 9 — Learning from losses (Part 11) — DONE (28 Nov 2026)

### 9a. Loss-analysis framework — DONE
- New pure module `predator/core/loss_analysis.py` (`LossAnalysis` /
  `classify_loss` / `LossAnalyzer` / `LossMonitor` / `SafeUpdater` /
  `build_daily_report` / `render_text`) + 13th agent
  `predator/core/agents/loss_learning.py` (`LossAgent`, topic
  `loss.daily_report` / `quant.loss_feedback`). The agent watches the
  paper lifecycle (fills, equity, snapshots, forecasts, consensus,
  ARBITER decisions, evaluations, regime, monitor) and turns every
  realized losing trade into a structured record — no trading, no
  sizing, no network, event time only.
- Classification (deterministic decision tree, first firing rule
  wins — AUDIT.md §15.1): `bad_execution` (E1 slippage ≥ 5× expected
  / E2 funding ≥ 50% of the loss / E3 filled < 50% of requested /
  E4 queue wait > 20 ticks) → `regime_change` (R1: known regime flip
  entry→exit) → `bad_prediction` (P1 overconfident bucket / P2 OOD
  entry / P3 misleading signals — positive evidence only) →
  `normal_loss` (default: a loss at stated p is expected (1−p) of the
  time). Every loss gets exactly one primary class; a clean 0.9-p
  loss is `normal_loss`, never a model failure.
- Each record carries: the failed prediction (head, stated p,
  calibration state at entry), regime entry vs exit, OOD flag +
  z-scores (vs the analyzer's running entry distribution — the head's
  EWZ stats are not exposed per tick, see §15.7), misleading signals
  (entry contribution vs winner mean), overconfidence verdict +
  bucket, execution quality (slippages, expected slippage, ratio,
  partial-fill ratio, funding paid + share, queue wait), detector
  type + its realized win rate (MEMORY/OutcomeStore base rate).
- Attribution found by the e2e test, not assumed: the ARBITER
  **decision** names the failed head (PREDICTOR re-emits a consensus
  every tick). Expected slippage is size-aware: the decision-tick
  book walked for the traded qty (the evaluator's cost model is sized
  for 0.1 qty and would call a 5.0-qty fill's 2.5 bps "5× expected").

### 9b. Model monitoring + safe online learning — DONE
- `LossMonitor`: per-head / per-regime / per-detector loss rate vs
  expected (1 − mean stated p), overconfidence trend, execution-cost
  trend. Measured (SYNTHETIC): a 0.9-p head realizing 0.5 over 20
  trades shows loss rate 0.50 vs expected 0.10 (excess +0.40) and is
  flagged; a calibrated head (0.6, 12/20) is not. Loss rates are over
  ALL matured trades, never losses only.
- Demotion through the EXISTING path: `CalibrationMonitor.demote()`
  is now the single demotion mechanism (the automatic skill demotion
  was refactored to call it); LOSS emits `quant.loss_feedback` with
  the evidence, QUANT re-checks the bar (n ≥ 20, excess ≥ 0.15) and
  demotes; weak reports demote nothing. Re-promotion stays the
  existing skill-based hysteresis path.
- `SafeUpdater`: max step 0.01 (a 0.5 proposal applies as 0.01),
  drift limit 0.05 (above it: damped + flagged, never applied at full
  strength), matured outcomes only (`resolved=False` raises; open
  positions drive no update). **No size-up after losses, ever**:
  multiplier identically 1.0; `Survivor.check_order` takes
  `loss_multiplier` and raises on anything outside (0, 1];
  SURVIVOR reads it from the LOSS agent via `build_system`
  (`survivor.loss_source`). Sizing after 3 consecutive losses equals
  sizing before, all else equal (tested).
- Bounded calibration offsets are computed, logged, persisted and
  reported — NOT injected into the live heads in this stage (live
  heads learn only from their own matured labels; auto-application
  needs OOS validation on real data, Stage 10).

### 9c. Reporting — DONE
- Typed per-event-time-day report (`loss.daily_report`, emitted at
  day rollover, buildable on demand): counts by class, worst losses,
  heads/detectors exceeding expectation, overconfidence +
  execution trends, actions taken (feedback sent, damped updates).
  `render_text` is the plain-text form Stage 12 renders in Telegram
  — no Telegram code here. Runtime `report()` gains a
  `loss_analysis` section (counts, worst losses, consecutive losses,
  size multiplier, heads exceeding expectation, offsets, current-day
  report).

### 9d. Tests — DONE
- New `predator/tests/test_loss_learning_stage9.py`: 23 tests
  (classification 7, overconfidence/OOD/misleading 3, winner/
  no-analysis 1, monitoring 2, no-size-up 1, drift guard 1,
  in-flight refusal 1, demotion path 2, persistence 2, report 1,
  e2e 2 incl. relay). E2E (SYNTHETIC, injected-consensus pattern —
  the real QUANT path stays UNTRUSTED on the synthetic edge,
  AUDIT.md §14.7): 1 losing trade (stop, pnl −2.0494) → 1
  `LossAnalysis`, `normal_loss`; relay (stop after the open,
  reload, continue) → identical loss records + identical ledger.
- One existing test updated, not weakened: the Stage 4 conformance
  test now expects 13 agents (LOSS joined).
- Full suite: **263 passed from the repo root (139.97 s) AND 263
  passed from inside `predator/` (138.34 s)** — `/tmp/pred-stage9-venv`
  (Python 3.12.3, pytest 9.2.0), 28 Nov 2026. Breakdown: 240 Stage
  1–8 + 23 new Stage 9. No regressions. All results synthetic where
  market data is involved. (Venv rebuilt from requirements.txt —
  the Stage 8 /tmp venv was lost with the /tmp reset.)
- Bugs found by the Stage 9 tests and fixed: queue wait measured
  decision→close (hold time) instead of decision→open fill;
  `calibration_state` compared unequal across a relay (monitor tuples
  vs JSON lists — contexts are now captured in JSON-normal form).

### Stage 9 — what remains / deferred
- **Trust-gate re-tune on real data (still open, Stage 8 §14.7).**
  The real QUANT path essentially never trades on the synthetic edge;
  all Stage 9 lifecycle evidence uses the injected-consensus pattern
  and the gate was NOT weakened. Re-tune needs live recordings
  (`state/predator/raw/`) first, then per-head skill / n_eff / t-stat
  measured on REAL labels — a parent/operator decision; the v2
  runtime is NOT wired into the live chain (merge decision after
  Stage 13).
- **OOD reference distribution**: the flag uses the analyzer's own
  running entry distribution, not the head's EWZ training stats
  (not exposed per tick) — Stage 10 work once real entries exist.
- **Thresholds are judgement, not fitted**: demotion bar (n ≥ 20,
  excess ≥ 0.15), overconfidence bar (n ≥ 10, gap > 0.15), E1 5× /
  E2 50% / E4 20 ticks — re-check once real losing trades accumulate.
- **Calibration offsets not auto-applied** to live heads (computed +
  reported only) — enabling that needs OOS validation on real data
  (Stage 10).
- **Loss volume**: exercised on 1–21 trades; monitoring aggregates
  only become meaningful at tens of resolved trades per bucket.

### Stage 10 prerequisites (now satisfied)
- The loss-learning framework exists with relay-proof persistence
  and a typed daily report — Stage 10 (backtesting) can consume loss
  analyses + monitoring aggregates as first-class inputs, and the
  trust-gate re-tune has its measurement harness (loss rate vs
  expected, per head, on real labels) ready.
- First live runtime run(s) to start accumulating real recordings
  (`state/predator/raw/`) remain operational work, unchanged from
  Stage 8.

## Stage 10 — Advanced backtesting (Part 12) — DONE (28 Nov 2026)

All numbers below are SYNTHETIC (deterministic generator, planted
flow->price edge; seeds 1/2) — no real recorded data exists yet. Full
evidence: `predator/AUDIT.md` §16; machine-readable report
`predator/stage10_report.json` (regenerable: `python
run_backtest_stage10.py` from `predator/`, ~40 s).

### 10a. Framework — DONE
- New pure module `predator/core/backtesting.py` (stdlib only) +
  `predator/core/collinear_learner.py` + runner
  `predator/run_backtest_stage10.py`. Walk-forward (disjoint windows,
  refit on train only), OOS (split defined BEFORE the run, held-out
  segment physically unseen by fitting), Monte Carlo (reshuffle +
  bootstrap, p5/p50/p95 of net PnL and max drawdown), ablation via the
  Stage 2/3 harnesses, one-at-a-time sensitivity sweeps + cliff
  detection, leakage/lookahead/universe guards that RAISE on
  constructed violations, regime-split metrics, shadow head, OOD
  reference wiring, trust-gate re-tune procedure.
- Costs: `CostModel.from_config` (taker 0.0004 / maker 0.0002 /
  impact kappa 10 bps, Stage 7); every backtest trade carries exact
  two-leg taker fees + slippage vs the fill-tick mid. No zero-cost
  backtest exists in this stage.
- `core/backtest.py` gained keyword-only `details=True` (report +
  ledger + equity curve); default return unchanged, no existing
  caller affected.
- Pooled walk-forward (n=12000, 4 folds, 272 trades): win 0.6507,
  PF 1.5312, expectancy +1.397, net +379.97 $, MDD 7.03%,
  fees 455.46 $, slippage 242.41 $, calibration skill +0.066,
  FPR 0.241, capture 0.035. OOS (held out 9600–12000): 158 trades,
  win 0.7722, PF 3.2767, net +529.17 $. Monte Carlo MDD p5/p50/p95 =
  3.11% / 4.57% / 7.26%. The 90% win-rate objective is NOT met
  (0.65 pooled) — investigated, not forced.
- **Headline finding — walk-forward instability:** folds 0–1 are
  strongly positive (+177 / +269 $) while folds 2–3 are negative
  (−32 / −34 $), and fold 2 barely trades (5 trades in 2000 ticks).
  The pooled number is two good windows outweighing two bad ones.
  Fold-level stability belongs in the acceptance criteria before any
  real-data claim (Stage 11).
- **Regime split:** QUIET net −3.49 $ (PF 0.98), ACTIVE +183.23 $,
  STRESSED +200.23 $ (win 0.79, PF 3.58). The edge lives in volatile
  regimes on this synthetic stream — the pooled win rate hides that.

### 10b. Re-tests + shadow head + re-tune — DONE
- **Hawkes: KEEP re-confirmed** (n=5000: margin +0.0640 over base).
- **CUSUM: REJECT re-confirmed** (margin −0.0011; incremental vs
  +hawkes +0.0052, below the bar — `+both` is now judged
  incrementally, fixing a wiring bug that would have flipped it to
  "keep" on Hawkes' edge).
- **PerpsPrior: REJECT as standalone trigger, re-confirmed**
  (forced skill −0.17/−0.28/−0.34, conf 0.3, never tradeable alone;
  learned prior cascade +0.0106 / exhaustion +0.0069 / none −0.0001 —
  stays a context signal).
- **Perps features: REJECT re-confirmed** (group reject at n=8000 and
  n=20000). Warning: the very_short margin flips sign with n
  (+0.1105 at n=8000, −0.0677 at n=20000, exact Stage 3
  reproduction) — future real-data re-tests must pre-register n and
  horizons before looking.
- **Collinearity-capable learner: REJECT both candidates.** Ridge
  (L2 0.1) margin −0.0416; whitened ridge margin +0.0046 — best
  candidate but inside noise, below the 0.01 bar. The perps rejection
  now stands on learner evidence too.
- **Shadow head: DO NOT PROMOTE.** Live skill +0.1142 vs shadow
  −0.7926 (n=4970, offset −4.7491). Finding: `SafeUpdater`'s
  cumulative offset is UNBOUNDED (per-step cap only) — it walked the
  shadow probability to ~0.009. Stage 11 follow-up: bound the
  cumulative offset and/or add decay before any auto-application.
  A synthetic shadow win would be reported, never applied.
- **Sensitivity:** LR plateau 0.001–0.005 (skill ~+0.22–0.23),
  decline above 0.01, **sign-flip cliff between lr 0.02 (+0.107)
  and 0.05 (−0.059)** — the measured reason production heads use
  flat low LRs.
- **Trust-gate re-tune: NO_CHANGE.** `state/predator/raw/` does not
  exist — no live run has ever been made, no real recordings, no real
  labels. The procedure was exercised on synthetic ticks (reproduces
  §14.7: very_short skill +0.054, n_eff 33.3, t 0.31, not trusted)
  and records the exact live-run command the operator must execute:
  `cd predator && python run_paper_v2.py --mode live`, then
  `python run_backtest_stage10.py --retune-only`. **The gate was not
  weakened.**
- **Leakage guards proven by constructed violations:** leaky feature
  caught, causal feature passes, future-dated provenance caught,
  lookahead fill caught, honest fill passes, DOGEUSDT refused.
- **OOD wiring closed at the wiring level:** head EWZ reference
  recoverable (`head_ewz_reference`), P2 flag tested (+4σ entry
  flagged, mean entry not). The LOSS agent still uses its own entry
  distribution at runtime — swapping in the head reference is a
  Stage 11 wiring item once real entries exist in volume.

### 10c. Tests — DONE
- New `predator/tests/test_backtesting_stage10.py`: 24 tests
  (metrics, costs, report round-trip, walk-forward no-overlap +
  fit-sees-train-only, OOS split-before-run, Monte Carlo sanity,
  ablation direction, sensitivity cliff, leakage guards, regime
  split, shadow head, re-tune procedure, collinear benchmark, OOD
  wiring).
- Full suite: **287 passed from the repo root (148.14 s) AND 287
  passed from inside `predator/` (147.36 s)** — `/tmp/pred-stage9-venv`
  (Python 3.12.3, pytest 9.2.0), 28 Nov 2026. Breakdown: 263 Stage
  1–9 + 24 new Stage 10. No regressions. All results synthetic where
  market data is involved.

### Stage 10 — what remains / deferred
- **Real-data run (still open, operator decision).** No live run has
  ever been made; `state/predator/raw/` does not exist. Until the
  operator runs `run_paper_v2.py --mode live` and recordings
  accumulate, every Stage 10 verdict is synthetic-only and the
  trust-gate re-tune, the Hawkes/PerpsPrior re-confirmations, the
  CUSUM re-test and the perps re-test all await real-data
  re-confirmation. The v2 runtime is NOT wired into the live chain
  (merge decision after Stage 13).
- **Walk-forward fold instability** (fold 2: 5 trades; folds 2–3
  negative) needs a diagnosis before any real-data claim; fold-level
  stability (fraction of folds with PF > 1) should join the
  acceptance criteria.
- **SafeUpdater cumulative offset unbounded** (reached −4.7491 in the
  shadow run) — bound it and/or add decay (Stage 11).
- **OOD reference swap-in** in the LOSS agent (wiring exists and is
  tested; the runtime swap waits for real entries in volume).
- **Correlation default still assumed 0.85, impact kappa (10 bps)
  uncalibrated, queue position an approximation** — all need real
  fills / real data (unchanged from Stage 8).
- **MEMORY linear-scan index past ~100k rows** (Stage 4/8 item,
  unchanged).

### Stage 11 prerequisites (now satisfied)
- The backtesting framework exists with a runnable report, leakage
  guards, walk-forward/OOS/Monte Carlo protocols and the re-tune
  procedure — Stage 11 (prop-firm adapter) can validate its risk
  rules against the same framework, and Stage 13 can reuse the
  report as the acceptance evidence.
- The first live runtime run(s) remain the blocking operational step
  for all real-data re-confirmation.

## Stage 11 — Prop-firm adapter (Part 13) — DONE (28 Nov 2026)

All numbers below are SYNTHETIC (same walk-forward as Stage 10,
n=12000, seeds 1/2) — no real recorded data exists yet. Full
evidence: `predator/AUDIT.md` §17; machine-readable report
`predator/stage11_report.json` (regenerable in ~2 s: `python
run_backtest_stage11.py` from `predator/`).

### 11a. Configurable risk-rules adapter — DONE
- New pure module `predator/core/propfirm.py` (stdlib only):
  `PropFirmRules` + `PropFirmAdapter` + `validate_challenge` +
  config loading (nested dicts, env vars `PROPFIRM_*`, JSON, and a
  stdlib-only YAML-subset parser — PyYAML is not in
  `requirements.txt` or the test venv, so the adapter must not
  depend on it). Wiring decision (recorded in the module docstring
  + AUDIT.md §17.1): the adapter sits AFTER SURVIVOR — ARBITER
  decides, SURVIVOR approves, then the adapter gates; an order is
  approved only when BOTH approve. SURVIVOR's veto is absolute and
  passed through verbatim; the adapter never sizes, places, or
  closes an order.
- 9 rules, each independently enableable: daily drawdown (static /
  trailing), overall drawdown (static / trailing), profit target,
  max leverage, position limits (per-symbol + total + max open),
  minimum trading days, news (MACRO provider events; NoOp provider
  => rule inert, reports "no calendar data", challenge marks news
  UNEVALUATED — never invents events, never blocks on absent data),
  weekend (Fri 21:00 → Mon 01:00 UTC event time; flat-before-
  weekend only REPORTS open positions), consistency (max single-day
  share of total profit, only when total > 0). Trailing math exact
  and tested (peak / day-peak / day-start references, fractions of
  the reference equity). Drawdown breaches latch until manual reset
  (SURVIVOR's manual-resume discipline).
- Config template `predator/config/propfirm_example.yaml` — clearly
  labeled EXAMPLE values, not any firm's rules. **No real firm's
  rules were researched, hardcoded, or claimed** (see AUDIT.md
  §17.2): no firm is named as permitting automated trading; the
  operator must check the firm's current official documentation
  first. `source` / `source_date` provenance fields exist for a
  future operator who loads published rules ("as published on
  <date>, verify before use").

### 11b. SafeUpdater cumulative-offset bound — DONE
- `core/loss_analysis.py`: cumulative offset clamped to ±0.5
  log-odds (`MAX_CUMULATIVE_OFFSET`), partial application up to the
  cap logged as `capped`; optional per-outcome `decay` (default 0.0)
  as an additional bound; persisted pre-Stage-11 offsets clamped on
  load. Proven: 5000 same-direction outcomes (the Stage 10 failure
  mode, which walked to −4.7491) now end at exactly −0.5 (mirror
  sequence +0.5); decay 0.1 converges to the −0.1 fixed point.
  Per-step cap (0.01) and drift guard (0.05) unchanged.

### 11c. Validation against the backtesting framework — DONE
- Runner `predator/run_backtest_stage11.py` re-runs the Stage 10
  walk-forward and replays it through `validate_challenge`
  (filtered-equity replay; one documented residual: the unfiltered
  curve's unrealized mark of a blocked trade, ~$3.06 here).
- EXAMPLE template: verdict PENDING — binding rule per-symbol
  notional cap 100% (first block ts=4009, $1999.85 vs $998.81);
  272 → 0 admitted; net +$379.97 → $0.00; foregone +$379.97. The
  backtest sizes via SURVIVOR's Stage 2 `size()` (leverage cap
  only), so its ~2x-equity notionals trip the example cap on every
  trade — a real finding about sizing compatibility, not a bug.
- Sizing-compatible variant (limits/leverage at 3x, other rules
  unchanged): verdict FAILED — binding rule trailing daily
  drawdown breach at ts=10006 (5.06% > 5%), latching and blocking
  the losing tail; 272 → 252 admitted; net +$379.97 → +$406.29;
  foregone −$26.32 (negative: the rules saved $26.32); win 0.6507 →
  0.6627, PF 1.5312 → 1.6407, MDD 7.03% → 5.25%; target reached.
  Remaining failures are properties of the synthetic run (one
  event-time day: min days 1 < 5, consistency 100% on day 0) — a
  multi-day run is needed before those rules can be measured
  non-trivially.

### 11d. Tests — DONE
- New `predator/tests/test_propfirm_stage11.py`: 25 tests (every
  rule, SURVIVOR supremacy, SafeUpdater bound + decay + legacy
  clamp, config loading incl. unknown-key rejection, backtest
  validation incl. the committed report's structure).
- Full suite: **312 passed from the repo root (148.56 s) AND 312
  passed from inside `predator/` (149.58 s)** — `/tmp/pred-stage9-venv`
  (Python 3.12.3, pytest 9.2.0), 28 Nov 2026. Breakdown: 287 Stage
  1–10 + 25 new Stage 11. No regressions, no existing test touched.

### Stage 11 — what remains / deferred
- **Multi-day validation**: the synthetic run spans one event-time
  day, so min-trading-days and consistency cannot be measured
  non-trivially yet (both fail by construction on 1-day data). A
  multi-day backtest or real recordings are needed — Stage 12/13
  validation item, not claimed here.
- **No real firm's rules loaded**: the template is EXAMPLE-only by
  design. Loading a real firm's published rules is operator work
  (check current official docs, set `source`/`source_date`).
- **Adapter not wired into the paper runtime**: `run_paper_v2.py`
  does not yet call the adapter — wiring it into the live decision
  path (after SURVIVOR, before EXECUTION) is Stage 12/13 work; the
  adapter is a library + validation now, not yet in the loop.
- **OOD reference swap-in in the LOSS agent** (Stage 10 item,
  unchanged): wiring exists and is tested; the runtime swap waits
  for real entries in volume.
- **Correlation default still assumed 0.85, impact kappa (10 bps)
  uncalibrated, queue position an approximation** — all need real
  fills / real data (unchanged from Stage 8).
- **MEMORY linear-scan index past ~100k rows** (Stage 4/8 item,
  unchanged).
- **Trust-gate re-tune / real-data run still open** (operator
  decision, unchanged from Stage 10): no live run has ever been
  made; `state/predator/raw/` does not exist.

### Stage 12 prerequisites (now satisfied)
- The prop-firm adapter exists as a tested library with config
  loading, SURVIVOR-supremacy proofs, and backtest validation —
  Stage 12 (Telegram) can expose its challenge status (verdict,
  binding rule, breaches, target, trading days) as read-only
  commands, and Stage 13 can wire it into the paper runtime after
  SURVIVOR. The SafeUpdater bound is closed, so the shadow-head
  auto-application question can be revisited on real data without
  the unbounded-walk failure mode.

## Stage 12 — Telegram control panel (Part 14) — DONE (28 Nov 2026)

All numbers below are SYNTHETIC (hand-built ticks, planted edges) —
no real recorded data exists yet. Full evidence: `predator/AUDIT.md`
§18. The v1 `telegram_ui/` is UNTOUCHED; the v2 panel is a separate
implementation on the v2 core (`predator/core/agents/telegram_panel.py`,
stdlib only — no python-telegram-bot dependency, so the v1 F-01
httpx/proxy crash class cannot recur; the live transport is stdlib
urllib long-polling).

### 12a. Full command list (Part 14) — DONE
- All 25 commands + /confirm: /start /help /status /dashboard
  /balance /positions /performance /profit /history /analysis /signals
  /market /opportunities /confidence /risk /drawdown /exposure /pause
  /resume /closeall /shutdown /restart /report /daily /weekly.
- Every command returns ACTUAL system data via `RuntimeStateProvider`
  (a `PaperRuntime` adapter): equity/positions/ledger, skill table,
  consensus + last ARBITER decision, RADAR tick + funding + feed
  health, HUNTER detector status + EVALUATOR outcomes, loss summary,
  prop-firm challenge status, Stage 10/11 committed reports
  (performance appends the walk-forward metrics + validation
  verdicts), MEMORY rows + MACRO availability. Where a source has no
  data yet the reply says so explicitly (tested: no trades / no
  consensus / no tick => "No closed trades yet" / "No consensus yet" /
  "no market tick seen yet", never an invented number).
- /report renders the Stage 9 daily loss report (`render_text`);
  /daily and /weekly roll the ledger up by event-time day (current
  day / last 7 days, with per-day PnL); a period with no trades says so.

### 12b. Real-time notifications — DONE
- `PanelEventBridge` (passive bus subscriber, NOT an agent — never in
  `build_system`, so it cannot stall the tick loop) translates: fills
  -> entry/exit (stop/target/time/manual_close_all), evaluated
  candidates at/above the ARBITER gate (p >= 0.55, net return >= 1 bp)
  -> opportunities, high-severity detector firings -> anomalies, halt
  / veto -> risk warnings, `loss.daily_report` -> daily report,
  `note_error` -> system errors.
- `PanelNotifier`: sync `put` (never raises), bounded queue (1000),
  per-kind rate limits (opportunity 5/60 s, entry 10/60 s, exit 10/60 s,
  risk 10/60 s, anomaly 5/60 s, error 5/60 s, daily 1/day — over-limit
  dropped + counted), retry with backoff (1 s doubling to 60 s),
  failed sends re-queued at the front (order preserved).

### 12c. Security — DONE
- Auth by `TELEGRAM_AUTHORIZED_USER_ID` (env only, comma-separated);
  unset => nobody authorized (fail closed). Strangers get silence, no
  acknowledgement of the system, no data; the attempt is audit-logged.
- Token in `TELEGRAM_BOT_TOKEN` env only; the panel never holds it,
  never logs it (transport logs method names only), never in state or
  audit log. Tests use no token at all (MockTransport).
- Audit log: JSONL under `state/predator/telegram_audit.jsonl`
  (gitignored): ts, user_id, authorized, command, args, result, detail.
- Rate limiting: 30 commands/user/60 s AND 10/user/command/60 s.
- Confirmations: /closeall /shutdown /restart NEVER execute bare;
  one-time 4-hex codes, TTL 300 s, single-use, bound to the requesting
  user. /pause /resume map to the typed `risk.control` halt/resume
  (manual-resume-only semantics preserved). Telegram NEVER bypasses
  SURVIVOR: the panel has no code path to an order, a fill, or a sizing
  decision.

### 12d. Telegram outage never stops the engine — DONE (proven)
- The panel runs as an isolated asyncio task next to the engine;
  `run_panel` catches every transport failure, logs, backs off and
  retries; the notifier has its own independent retry loop. The engine
  starts and runs WITHOUT Telegram when the token or user id is absent
  (`--telegram` prints "not configured — running WITHOUT Telegram").
- Proven by test: transport killed mid-run -> engine keeps trading
  (ticks 72 -> 80 while down, position opens), notifications queue,
  queue drains exactly once on reconnect, zero crashes.
- Bug found en route (fixed): a fast-returning transport made
  `run_panel` busy-loop `poll()` with no sleep and starved the engine
  task (debug run printed nothing in 40 s) — now a 0.05 s idle sleep
  when a poll returns no updates (the real long-poll blocks
  server-side, so this costs nothing in production).

### 12e. Prop-firm adapter wired into the runtime — DONE (Stage 11 deferred item 3, CLOSED)
- `run_paper_v2.py --propfirm <path>` enables the adapter; disabled
  by default. `PaperRuntime` builds it (rules via `load_rules`, MACRO
  provider from the runtime) and sets it on `SurvivorAgent.propfirm`;
  `_on_decision` gates AFTER `sv.check_order` — an order is approved
  only when BOTH approve, an adapter veto emits the same `TOPIC_VETO`,
  and a SURVIVOR veto is never even consulted by the adapter
  (`n_checked` stays 0). Adapter sees the same equity stream (eager
  breach detection) and fills; its state persists as
  `core_propfirm_<name>` (relay proven). Evidence (SYNTHETIC): tight
  50% per-symbol cap blocks the SURVIVOR-approved 6.0 order (0 trades,
  `n_checked=1, n_blocked=1`, veto names the cap); the EXAMPLE template
  passes it (1 trade, target close). `report()` gains `propfirm`
  (challenge status) + `propfirm_configured` + shutdown/restart flags.
- Close-all path: new topic `order.close_all`; EXECUTION records the
  request and closes on the next snapshot tick(s) through the shared
  `_close_position` helper (same `acct.close` + `order.fill` as a
  stop/target exit, ledger reason `manual_close_all`), preceded by a
  `risk.control` halt. Measured: the bus delivers a round's messages
  concurrently, so the close lands within the next couple of market
  ticks, not guaranteed on the very next one (panel replies say so;
  the close-request flag is in-memory only — the halt persists, so a
  relay restart can open nothing new).

### 12f. Tests — DONE
- New `predator/tests/test_telegram_stage12.py`: 32 tests (command
  inventory on a canned state built from a real PaperRuntime lifecycle
  report, missing-source honesty, auth, env parsing, rate limits,
  confirmations, audit log, notification translation + rate limits +
  overflow, outage resilience, real-runtime pause/resume/closeall/
  shutdown, prop-firm block/pass/never-unblock-veto/disabled/
  relay, provider reads on a real runtime).
- Full suite: **344 passed from the repo root (153.24 s) AND 344 passed
  from inside `predator/` (150.31 s)** — `/tmp/pred-stage9-venv`
  (Python 3.12.3, pytest 9.2.0), 28 Nov 2026. Breakdown: 312 Stage
  1–11 + 32 new Stage 12. No regressions, no existing test touched
  (three modules extended additively: `messages.py` gained
  `TOPIC_CLOSE_ALL`; `execution_agent.py` gained the close-all request
  + shared `_close_position`; `survivor_agent.py` gained the optional
  post-SURVIVOR prop-firm gate; `paper_runtime.py` gained the wiring
  + flags + report section). Also 32/32 with hostile bracketed-IPv6
  `no_proxy` set. All results synthetic where market data is involved.

### Stage 12 — what remains / deferred
- **No live Telegram session has ever been run.** The panel is proven
  against MockTransport + the real runtime; the first real run needs
  the operator to set `TELEGRAM_BOT_TOKEN` +
  `TELEGRAM_AUTHORIZED_USER_ID` (GitHub Secrets on the runner, env
  vars locally) and launch `run_paper_v2.py --telegram`. The v2 runtime
  is NOT wired into the live chain (merge decision after Stage 13).
- **Close-request flag is in-memory only** (see 12e): if a relay
  restart lands between the request and the next tick, the operator
  re-issues /closeall; the halt persists, so nothing new can open.
- **Multi-day validation** (Stage 11 item, unchanged): min-trading-days
  and consistency cannot be measured non-trivially on 1-day synthetic
  runs — a multi-day backtest or real recordings are needed (Stage 13
  validation item).
- **No real firm's rules loaded** (unchanged): the template is
  EXAMPLE-only by design; loading a real firm's published rules is
  operator work (check current official docs, set `source` /
  `source_date`).
- **OOD reference swap-in in the LOSS agent** (Stage 10 item,
  unchanged): wiring exists and is tested; the runtime swap waits for
  real entries in volume.
- **Correlation default still assumed 0.85, impact kappa (10 bps)
  uncalibrated, queue position an approximation** — all need real
  fills / real data (unchanged from Stage 8).
- **MEMORY linear-scan index past ~100k rows** (Stage 4/8 item,
  unchanged).
- **Trust-gate re-tune / real-data run still open** (operator
  decision, unchanged from Stage 10): no live run has ever been
  made; `state/predator/raw/` does not exist.

### Stage 13 prerequisites (now satisfied)
- The Telegram panel exists with all 25 commands on live runtime
  state, notifications, security (auth/rate-limit/confirmation/audit)
  and outage proof — Stage 13 (hardening + docs) can treat the panel
  as a finished component: install instructions, launch command
  (`run_paper_v2.py --telegram`), and architecture docs only need to
  describe it, not build it. The prop-firm adapter is wired into the
  runtime, closing the last Stage 11 deferred item.

## Stage 13 — Hardening + docs (Parts 15 + 18) — DONE (28 Nov 2026)

Final stage. No live run, no merge to main, no wiring of the v2
runtime into the never-stop chain. Full evidence: `predator/AUDIT.md`
§19; architecture: `predator/ARCHITECTURE.md` (new).

### 13a. Final hardening pass — DONE
- **Fresh-venv full suite (both invocations).** Venv built from
  `predator/requirements.txt` at `~/workspace/pred-stage13-venv`
  (Python 3.12.3, pytest 9.2.0 — not a reused `/tmp` venv):
  **344/344 green from the repo root (142.52 s) AND 344/344 from
  inside `predator/` (143.68 s)** on the pre-Stage-13 code; **350/350
  both invocations** after the 6 new Stage 13 tests — root 199.20 s,
  inside `predator/` 284.27 s (VM-throttle-inflated wall time; same
  350 tests, zero failures). No test weakened.
- **Secrets scan — clean (zero hits).** BotFather token shapes,
  secret assignments, PEM markers across `predator/` + workflows +
  config. Only allowed occurrences: env-var names
  (`TELEGRAM_BOT_TOKEN` etc., read via `os.environ.get`, never
  assigned) and clearly-fake test values (`"SECRET"`,
  `"fake-token-for-test-only"`, `"123456:" + "A" * 35` built at
  runtime). `.env.example` token value verified placeholder-shaped
  (no digits, no colon). **Finding fixed: the Telegram audit log was
  NOT gitignored** (Stage 12 claimed it was; `git check-ignore`
  proved otherwise) — now in `.gitignore`, enforced by test.
- **Dependency audit.** All 7 requirements used (see AUDIT.md §19.3);
  none unused. v2 Telegram panel verified stdlib-only (urllib
  long-polling — no python-telegram-bot, no F-01 crash class).
  All deps are `>=` minimums with no lockfile (F-19, still open —
  a lock belongs on the deployment runner, recorded not fixed).
- **Launch-command end-to-end check (clean state dirs, fresh venv).**
  Synthetic 1500 ticks exit 0 (0 trades, equity 1000.0 — the
  untrusted QUANT path correctly does not trade on the synthetic
  edge); recorded 130 s replayed twice, identical; relay 86 + 44
  (skip 86) exit 0; `--telegram` with no env vars prints "not
  configured — running WITHOUT Telegram", exit 0; `--propfirm`
  example exit 0; `TRADING_MODE=LIVE` exits 1 with `RuntimeError:
  Live trading is not implemented. PAPER only.` Backtest runners
  regenerate both committed reports, exit 0.
- **Report regeneration finding (recorded, not hidden).** The
  regenerated `stage10_report.json` flips the shadow-head verdict:
  shadow +0.2121 vs live +0.1142 (margin +0.0979, offset clamped at
  −0.5) vs the committed pre-bound −0.7926 / −4.7491. Cause: the
  Stage 11 ±0.5 SafeUpdater bound — the bound works as intended.
  Promotion policy UNCHANGED: synthetic-only, needs real-data OOS
  confirmation. Do not cite +0.0979 as a live edge.
- **Open-item decisions.** FIXED: close-request flag persistence
  (now in `core_execution_<name>` state, relay-proven by test —
  incl. saving the cleared flag after a served close) + audit-log
  gitignore. DECIDED: signed-approval scheme NOT implemented — the
  bus is in-process/in-memory, every producer is in the same process
  under the same operator, so a same-process key adds zero security;
  the guarantee is structural (only `survivor_agent.py:341` ever
  emits `survivor_approved: True`, grep-verified) + flag gate +
  veto tests. Revisit trigger: bus ever crossing a process/network
  boundary or accepting external order input. DEFERRED with reasons:
  multi-day prop-firm validation; real-firm rules loading; OOD
  swap-in in the LOSS agent; trust-gate re-tune / real-data run;
  assumed 0.85 correlation; uncalibrated impact kappa (10 bps);
  MEMORY linear-scan index past ~100k rows; walk-forward fold
  instability diagnosis; perps re-test (needs a new
  collinearity-capable learner — rejected in Stage 10, don't redo);
  no funding timer; per-adapter→head `data_ok` mapping;
  multi-symbol support; ARBITER cannot yet request limit/TWAP
  orders; no lockfile. (Full list: `ARCHITECTURE.md` §10.)

### 13b. Documentation (Part 18 deliverables) — DONE
- `predator/ARCHITECTURE.md` (new): system overview (text diagram:
  adapters → DataLayer → agents → ARBITER → SURVIVOR → [PropFirm] →
  execution → ledger), module inventory (every module, one line),
  agent inventory (13 agents + 23 topics), decision + risk flow,
  persistence map (what survives a 6 h relay and where),
  configuration reference (every env var + config file, defaults,
  PAPER-only guard), known limitations + honest open items.
- `predator/README.md`: fresh-clone install (venv, requirements,
  env vars), launch commands (synthetic / recorded / live-operator),
  Telegram setup (env vars only, no token in repo), prop-firm config
  usage, backtest + re-tune procedure, test-suite instructions.
  Root `README.md` v2 section updated to reference the new docs and
  the Stage 13 result.
- `predator/AUDIT.md`: §19 (hardening results, secrets scan,
  dependency audit, launch-check evidence, open-item decisions incl.
  the signed-approval verdict, shadow-head flip).

### 13c. Tests — DONE
- New `predator/tests/test_hardening_stage13.py`: 6 tests
  (close-request relay ×3, secrets scan, `.env.example` placeholder
  check, audit-log gitignore check). All pass. Tests are
  cwd-independent and proxy-proof. Full suite: **350 passed from the
  repo root (199.20 s) AND 350 passed from inside `predator/`
  (284.27 s, VM-throttle-inflated)** — fresh venv, 28 Nov 2026. Breakdown: 344 Stage 1–12 + 6 new Stage 13. No
  regressions. All results synthetic where market data is involved.

### Stage 13 — what remains / deferred
- Everything in the "what remains" list below. Stage 13 fixed the
  two small safe items it could (close-request persistence, audit-log
  gitignore) and decided the signed-approval question explicitly.
  The remaining work is operational (live recording run, real-data
  re-tune, real-firm rules) or research (fold-instability diagnosis,
  collinearity-capable learner, MEMORY index) — none of it is a
  Stage 13 code fix, and none of it was silently dropped.

## Merge-readiness assessment (Stage 13, for the parent)

**What is proven.** The complete PAPER system is implemented and
hardened: 13 stages, 350/350 tests green in a fresh venv from both
invocations, secrets scan clean (and now enforced by test),
dependency audit done, every documented launch command verified
end to end (synthetic + recorded + relay + Telegram-degraded +
prop-firm + LIVE refusal), relay persistence proven exact, SURVIVOR
supremacy proven on every approval path, Telegram panel complete
with security properties and outage proof. Docs are complete
(ARCHITECTURE.md, README install/launch, DEVELOPMENT_STATUS,
AUDIT §19). The v1 live bot on `main` was never touched.

**What is NOT proven.** No real recorded data exists; no live run
has ever been made (no live Telegram session either); every
performance number is SYNTHETIC (planted edge, seeds 1/2). The
trust gate has never been re-tuned on real data and the real QUANT
path essentially never trades on the synthetic edge. The 90%
win-rate objective is NOT met (0.65 pooled walk-forward). Walk-forward
fold instability is undiagnosed (fold 2: 5 trades; folds 2–3
negative). Correlation 0.85 is assumed, impact kappa 10 bps
uncalibrated, queue position an approximation. The shadow-head
"win" (+0.0979) is synthetic-only and promotes nothing.

**What the parent/operator must do before any merge to main:**
1. Review this Stage 13 report + `ARCHITECTURE.md` §8/§10 and the
   open-item decisions (esp. the signed-approval verdict).
2. Decide the live recording run: `cd predator &&
   python run_paper_v2.py --mode live` (operator-only) to start
   accumulating `state/predator/raw/` — the blocking step for all
   real-data work.
3. After recordings accumulate, run the trust-gate re-tune
   (`python run_backtest_stage10.py --retune-only`) and decide
   explicitly whether the gate changes; do NOT weaken it to make
   the system trade.
4. Load a real firm's published rules (if a prop-firm deployment is
   wanted) after checking its current official docs; set
   `source`/`source_date`.
5. Only then decide the merge. The merge itself is a parent decision
   — this stage deliberately does NOT merge, and the v2 runtime is
   NOT wired into the never-stop chain.

## Stages (in order — each: implement, test, fix, document, integrate, report)

1. **Data layer (Part 6)** — DONE (28 Nov 2026, see above).
2. **LPI engine (Part 3)** — DONE (28 Nov 2026, see above — Claude core integrated + warm-up, calibration, persistence, live-feed wiring, 2 experimental models with OOS evidence; HMM / forced-flow / multi-horizon deferred to Stage 3).
3. **Prediction engine (Part 7)** — DONE (28 Nov 2026, see above — multi-horizon LPI, calibration monitoring, HMM regime, forced-flow replaced by a learned prior, perps features rejected on OOS evidence).
4. **Agents (Part 4)** — DONE (28 Nov 2026, see above — 11 quant-module agents, typed message bus, orchestrator with per-agent timeouts, SURVIVOR absolute veto with persisted risk state (F-02 closed), MACRO NoOp/file providers, MEMORY SQLite recall).
5. **Opportunity discovery + evaluation (Part 5)** — DONE (28 Nov 2026, see above — 14 detection types + EVALUATOR agent + calibrated evaluation; LIQUIDITY true cancel tracking closed as a limitation, proxy only).
6. **ARBITER + SURVIVOR (Part 8)** — DONE (28 Nov 2026, see above — full decision engine BUY/SELL/WAIT/REJECT with replayable decisions, complete SURVIVOR enforcement incl. sizing, correlation, leverage, emergency halt + manual-resume-only un-halt, persisted risk state v2).
7. **Execution engine (Part 9)** — DONE (28 Nov 2026, see below — realistic paper fills: queue, partial fills, slippage, impact, latency, funding).
8. **Paper trading (Part 10)** — DONE (28 Nov 2026, see below — integrated v2 paper runtime `run_paper_v2.py`, 3 modes, relay-proof persistence, GTC expiry, funding + data_ok + error-count wiring, live recorder started; 240/240 green).
9. **Learning from losses (Part 11)** — DONE (28 Nov 2026, see above — loss-analysis framework + monitoring aggregates + safe-update guardrails + daily loss report, 13th agent, relay-proof; 263/263 green).
10. **Backtesting (Part 12)** — DONE (28 Nov 2026, see below — full framework: walk-forward, OOS, Monte Carlo, ablation, sensitivity, leakage/lookahead guards, regime split, shadow head, trust-gate re-tune procedure; re-tests Hawkes/CUSUM/PerpsPrior/perps/collinear learner; 287/287 green).
11. **Prop-firm adapter (Part 13)** — DONE (28 Nov 2026, see above — configurable risk-rules adapter after SURVIVOR, SafeUpdater cumulative-offset bound ±0.5, backtest validation vs the Stage 10 framework; example template only, no real firm's rules claimed; 312/312 green).
12. **Telegram (Part 14)** — DONE (28 Nov 2026, see below — full command list on live runtime state, real-time notifications, auth/rate-limit/confirmation/audit security, outage-proof panel, prop-firm adapter wired into the runtime; 344/344 green).
13. **Hardening + docs (Parts 15, 18)** — DONE (28 Nov 2026, see below — fresh-venv green suite 350/350 both invocations, secrets scan clean + enforced by test, dependency audit, launch commands verified end to end, close-request flag persisted, signed-approval scheme decided NOT implemented with the trigger for revisiting, ARCHITECTURE.md + README install/launch docs + merge-readiness assessment; 350/350 green).

## State / continuation

- If interrupted: this file + `predator/MISSION.md` + branch `predator-v2` are the whole state. Resume at the first stage marked not-DONE above.
- Never merge to `main` without green tests + parent approval. Never touch the live v1 chain.
- No fabricated results anywhere. Every performance claim cites a test/backtest run.
