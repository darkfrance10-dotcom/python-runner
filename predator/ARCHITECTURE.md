# PROJECT PREDATOR v2 — ARCHITECTURE

Branch `predator-v2`. PAPER ONLY — no live order-placement code exists
anywhere in this tree. All market-data results so far are SYNTHETIC;
no real recorded data exists yet (see §8). Full stage-by-stage
evidence: `DEVELOPMENT_STATUS.md`. Measured evidence and rejected
models: `AUDIT.md`.

## 1. System overview

One event path for everything — live == replay == backtest. The engine
consumes typed events on **event time** (never wall clock in the hot
path), decides once per tick, and persists every piece of state that
must survive the 6 h relay restart.

```
                         ┌──────────────┐
  OKX WS/REST (perps,    │  DataLayer   │  typed events: Trade, BookUpdate,
  primary) ─────────────►│  adapters +  │  Funding, OpenInterest, MarkPrice,
  Bybit WS (secondary) ─►│  StreamManager│  Liquidation, Kline
  Binance Vision (spot)  │  + Recorder  │  raw JSONL -> state/predator/raw/
                         └──────┬───────┘
                                │  per-second Ticks (live_feed) /
                                │  deterministic replay (recorded)
                         ┌──────▼───────┐
                         │  Agent bus   │  13 quant-module agents, typed
                         │  (MessageBus)│  messages, per-agent timeouts
                         └──────┬───────┘
   RADAR ──► FLOW / LIQUIDITY ──► QUANT (multi-horizon LPI + regime)
     │            │                    │  + HUNTER (14 detectors)
     │            └────► MEMORY ──► PREDICTOR (consensus, tradeable only)
     │                         EVALUATOR (calibrated p, net return, costs)
     │                                    │
     │                              ┌─────▼──────┐
     │                              │  ARBITER   │  BUY / SELL / WAIT / REJECT
     │                              │  (decide_full) + reasons, replayable
     │                              └─────┬──────┘
     │                              ┌─────▼──────┐
     │                              │  SURVIVOR  │  ABSOLUTE veto, sizing, halts
     │                              │  (check_order)  never bypassed
     │                              └─────┬──────┘
     │                              ┌─────▼──────┐
     │                              │  PropFirm  │  optional, AFTER SURVIVOR;
     │                              │  adapter   │  both must approve
     │                              └─────┬──────┘
     │                              ┌─────▼──────┐
     │                              │  EXECUTION │  market/limit, queue, partial
     │                              │  (paper)   │  fills, impact, latency,
     │                              │            │  funding, TWAP
     │                              └─────┬──────┘
     │                         ledger / equity / drawdown (PaperAccount)
     │                                    │
     │                              ┌─────▼──────┐
     │                              │  LOSS      │  loss classification, monitor,
     │                              │  (Stage 9) │  safe updates, daily report
     │                              └────────────┘
   Telegram panel (Stage 12) ── reads live runtime state, sends
   notifications; NEVER issues orders. /pause /resume -> risk.control;
   /closeall -> risk.control halt + order.close_all.
```

Decision flow per tick: RADAR publishes a snapshot (tick + book +
per-feed health) → FLOW / LIQUIDITY publish metrics → QUANT publishes
forecasts + monitor + regime → HUNTER publishes candidates →
EVALUATOR publishes evaluated candidates → PREDICTOR publishes one
consensus → ARBITER decides → SURVIVOR approves or vetoes →
(prop-firm adapter gates, if enabled) → EXECUTION fills on the next
tick's book. Every decision carries its reasons and the snapshot it was
based on, so it is replayable.

Risk flow: SURVIVOR is consulted on every order and can veto for any
of: halted (drawdown / daily loss / feed outage / repeated errors /
manual), sizing caps (leverage, per-symbol 60%, total 150%,
correlation-adjusted 100%), exposure, or a prop-firm rule breach.
A veto produces `order.veto` on the bus and zero fills — proven on
every approval path, including forged approvals (see §5). Halts are
manual-resume-only; daily-loss halts clear at the event-time day
boundary, max-drawdown halts never clear automatically.

## 2. Module inventory — `predator/core/`

| Module | Purpose + key invariants |
|---|---|
| `config.py` (76) | `Config` dataclass; `__post_init__` raises unless PAPER + live-off. Fees, impact kappa 10 bps (uncalibrated modelling choice), exposure caps, GTC TTL 30 s, trust-gate params. |
| `types.py` (13) | `Tick` (immutable core tick: mid, bids/asks, buy/sell vol). |
| `lpi.py` (435) | LPI v1: online logit on flow/return/imbalance/flow-ret + Hawkes (KEPT, OOS +0.0149 over base, synthetic). CUSUM REJECTED (default OFF). Warm-up gate 500 labels; LR schedule 0.10→0.02. |
| `calibration.py` (120) | Platt scaling trained ONLY on raw outputs (audit F-04 fix); 70/30 held-out acceptance; slope-only variant for long horizons. |
| `monitoring.py` (338) | `CalibrationMonitor` per head: rolling Brier skill vs base rate, overlap-adjusted effective n, Holm correction, demote/re-promote hysteresis + 500-label cooldown. |
| `horizons.py` (287) | `MultiHorizonLPI`: one online-logit head per horizon (30/300/900/3600 ticks), own pending queue per head (no lookahead). `tradeable()` = warmed + live + monitor-trusted. |
| `regime.py` (256) | `RegimeEngine` wraps the v1 HMM; non-blocking refit in a background thread; volatility-transition fallback, recorded in `mode`. State persists incl. filter alpha. |
| `perps.py` (281) | `PerpsState`/`PerpsFeed`: funding/OI/liquidation/mark → 4 z-scored features. REJECTED as model inputs (default OFF): collinear features the online learner cannot exploit (Stage 3/10 evidence). |
| `forced_flow.py` (232) | v1 forced-flow priors REJECTED as a trigger (negative Brier skill on every synthetic scenario); replaced by learned `PerpsPrior` (context signal only). |
| `persistence.py` (124) | Learned-state save/load via the Stage 1 state store (`core_lpi_<name>`, `core_mh_<name>`, `core_regime_<name>`); round-trip proven exact. |
| `live_feed.py` (141) | Stage 1 typed events → per-second core Ticks (perps book preferred, Vision spot fallback); Funding/OI/Liquidation/Kline counted, never silently dropped. |
| `recorded.py` (47) | `run_recorded` over Stage 1 deterministic replay files, one LPI per symbol. |
| `replay.py` (55) | `synthetic()` deterministic generator (planted flow→price edge) + `synthetic_with_perps`; SYNTHETIC only. |
| `ablation.py` (89) / `ablation3.py` (111) | Keep/reject harnesses (Stage 2 / Stage 3): train seed 1, freeze, test seed 2, control signal=0; keep bar OOS calibrated skill margin > 0.01. |
| `collinear_learner.py` (207) | Ridge / whitened-ridge candidates for the perps re-test. Both REJECTED (Stage 10): best margin +0.0046, below the 0.01 bar. |
| `survivor.py` (279) | Pure SURVIVOR: `check_order` (single enforcement entry), sizing caps, emergency halts, manual-resume-only, day rollover on event time. |
| `sizing.py` (135) | Risk-amount sizing: qty = equity × risk_per_trade / stop distance, capped by leverage / per-symbol / total / correlation-adjusted exposure; every binding cap named. |
| `correlation.py` (183) | Measured Pearson correlations (≥30 overlapping observations); until measured, every BTC/ETH/SOL pair ASSUMED 0.85 (labelled, conservative end of published ranges). |
| `arbiter.py` (8) | Re-export shim for the Stage 2 Arbiter v0 (superseded by `agents/decision.py`). |
| `execution.py` (79) | `PaperAccount`: cash / ledger / position bookkeeping; `open_filled` / `add_to_position` (TWAP children, limit remainders accumulate at weighted-average entry). |
| `execution_engine.py` (495) | Pure fill model: market/limit, strict trade-through for resting limits, queue-ahead approximation, partial fills, GTC/IOC/FOK, linear impact (kappa 10 bps, uncalibrated), 1-tick latency, funding ledger, TWAP splitter. |
| `backtest.py` (103) | Stage 2 backtest runner (`run`, day rollover, periodic save; `details=True` keyword added Stage 10). |
| `backtesting.py` (1232) | Stage 10 framework: walk-forward, OOS, Monte Carlo, ablation, sensitivity + cliff detection, leakage/lookahead/universe guards (RAISE on constructed violations), regime split, shadow head, re-tune procedure. |
| `loss_analysis.py` (983) | Stage 9: loss classification tree (bad_execution → regime_change → bad_prediction → normal_loss), `LossMonitor`, `SafeUpdater` (per-step cap 0.01, drift guard 0.05, cumulative offset clamped ±0.5, Stage 11), daily report + `render_text`. |
| `propfirm.py` (999) | Stage 11: 9 configurable rules after SURVIVOR (daily/overall drawdown static+trailing, profit target, leverage, position limits, min trading days, news, weekend, consistency); config from nested dicts / env `PROPFIRM_*` / JSON / YAML-subset (no PyYAML dependency). |
| `paper_runtime.py` (529) | Stage 8: `PaperRuntime` — wires `build_system` + `Orchestrator.run`; 3 modes (synthetic / recorded / live); relay persistence; GTC expiry; funding + data_ok + error-count wiring; live recorder. |

## 3. Module inventory — `predator/core/agents/` (13 agents + panel)

| Agent / module | Purpose + key invariants |
|---|---|
| `messages.py` (96) | Frozen `AgentMessage` + 23-topic vocabulary (`market.*`, `opportunity.*`, `prediction.*`, `decision`, `order.*`, `account.equity`, `risk.*`, `quant.loss_feedback`, `loss.daily_report`). Unknown topic / bad payload refused at construction. |
| `bus.py` (56) | Bounded pub/sub (1000/queue); full-queue publishes DROP and count, never block the publisher. |
| `base.py` (93) | `Agent`: topics, async `on_message`/`tick`/`start`/`stop`, latency + error counters in `health()`. |
| `orchestrator.py` (118) | Concurrent delivery with per-agent timeouts (a slow agent is counted and dropped, never blocks the loop); `step(tick)` pumps to quiescence (25 rounds max). |
| `system.py` (95) | `build_system()` wires all 13 agents onto one bus. |
| `radar.py` (217) | Core Ticks + Stage 1 typed events in; `market.snapshot` + `market.feed_health` out (per-feed `data_ok`, staleness on event time); perps summary + per-venue mids. |
| `flow.py` (128) | OFI, buy/sell intensity, Hawkes excitation. |
| `liquidity.py` (122) | Depth, imbalance, spread, top-share, replenishment, `cancel_proxy` (net depth change minus traded volume — labelled a proxy; true per-order cancels are unmeasurable from public feeds). |
| `hunter.py` (124) | Thin bus wrapper around `detectors.py`; 10-tick cooldown per type/symbol. |
| `detectors.py` (840) | `DetectorEngine`: all 14 Part 5 detection types, each with definition + thresholds + inputs in `DETECTOR_SPECS`; `status()` lists unavailable types with the reason. Synthetic keep = fires on its planted signature, silent on the paired control (20/20 vs 0/20) — NOT a real-market edge. |
| `quant.py` (203) | Owns the Stage 3 multi-horizon engine + monitors + HMM regime; emits forecasts + skill table + regime state. |
| `predictor.py` (86) | Selects the tradeable horizon (`tradeable()` re-checked on the forecast payload); emits one consensus; never steps a model. |
| `macro.py` (118) | Pluggable provider interface; `NoOpMacroProvider` (explicit "no macro data") + `FileMacroProvider` (events JSONL only). No real calendar feed; never fabricated events. |
| `memory.py` (212) | SQLite `state/predator/memory.db`; feature-vector snapshots + outcomes resolved only from later prices; k-NN recall + base rate (None when unknown, never 0.5). Linear scan — no index past ~100k rows (open item). |
| `decision.py` (398) | Pure `decide_full`: BUY/SELL/WAIT/REJECT from consensus + trust + evaluation + feasibility + regime + memory + macro + exposure. WAIT = may improve; REJECT = dead. Every missing input named in `missing_inputs`. |
| `arbiter_agent.py` (234) | Bus wrapper for `decide_full`; emits the full decision incl. `tp_bps`/`sl_bps`/`intended_size`. Cannot yet request limit/TWAP execution (open item). |
| `survivor_agent.py` (344) | Bus wrapper for `survivor.py`; `risk.control` halt/resume; feed-outage halts from RADAR; eager halt check on every equity update; optional post-SURVIVOR prop-firm gate. |
| `execution_agent.py` (598) | Wraps `execution_engine.py` + `PaperAccount`. Single entry point: `order.approved` with `survivor_approved: True` — for EVERY order type/path. Fill records carry the FILLED qty. Close-all: `order.close_all` → request persisted (Stage 13) → close on the next snapshot tick through the normal close path. |
| `evaluator.py` (128) / `evaluation.py` (386) | EVALUATOR agent + pure evaluation: calibrated p (never the raw detection score), expected return net of costs, MAE/MFE/time-to-target/invalidation from MEASURED outcomes only (≥20 resolved, else `insufficient_history`). |
| `loss_learning.py` (423) | LOSS agent (13th): turns every realized losing trade into a structured record; demotion only via the existing `CalibrationMonitor.demote()` path after QUANT re-checks the bar; size multiplier identically 1.0 (never size up after losses). |
| `telegram_panel.py` (1543) | Stage 12 panel: all 25 Part 14 commands + `/confirm`, on live runtime state; stdlib only (urllib long-polling — no python-telegram-bot, so the v1 F-01 httpx/proxy crash class cannot recur). See §6. |

## 4. Module inventory — `predator/data/` + runners + v1 tree

| Module | Purpose + key invariants |
|---|---|
| `data/types.py` (220) | Frozen typed events (Trade, BookUpdate, Funding, OpenInterest, MarkPrice, Liquidation, Kline): exchange ts + ingest ts kept separate; JSONL-serializable with a type tag. |
| `data/adapters/base.py` (166) | `ExchangeAdapter` ABC with injectable REST/WS transports (no real network in unit tests); aiohttp/websockets imported lazily. |
| `data/adapters/okx.py` (200) | OKX perps, PRIMARY source (fully reachable from US runners: REST + WS). `BTCUSDT` ↔ `BTC-USDT-SWAP`. |
| `data/adapters/bybit.py` (153) | Bybit perps, WS-only secondary (REST 403 CloudFront geo-block from US runners; soft-fails). No liquidation WS topic for linear contracts; no public OI WS topic. |
| `data/adapters/binance_vision.py` (80) | Binance Vision spot anchor (binance.com = HTTP 451 from US runners). |
| `data/stream.py` (234) | `StreamManager`: one task per (adapter, symbol); reconnect with exponential backoff (1 s ×2, cap 60 s); heartbeat/staleness; sequence validation (OKX `prev_seq` chaining; monotonic elsewhere); duplicate detection; gaps logged + flagged, NEVER filled with invented data. |
| `data/feed.py` (90) | `DataLayer` supervisor: starts safely with ANY subset of feeds, including zero; serves spot when all perps are down. |
| `data/store.py` (131) | Append-only JSONL under `state/predator/raw/`, one file per UTC day + 256 MB rotation, fsync every 500 writes; writes only AFTER a successful dequeue (recording == what the engine saw). |
| `data/replay.py` (48) | `replay_files()` / `Replay`: exactly the recorded events in order, no wall-clock dependence. |
| `data/state_store.py` (133) | Versioned learned-state store: SQLite `state/predator/state.db` (WAL), atomic single-transaction writes; old versions load with a warning, corrupt payloads return None — never a crash. |
| `run_paper_v2.py` (154) | THE launch command (see §7): `--mode synthetic|recorded|live`, `--telegram`, `--propfirm`. PAPER guard at startup. |
| `run_backtest_stage10.py` / `run_backtest_stage11.py` | Regenerable report runners (`stage10_report.json` / `stage11_report.json`). |
| `run_core_paper.py` / `run_core_ablation.py` | Stage 2/3 harness runners (superseded by `run_paper_v2.py` for v2 work, kept). |
| `probe_exchanges.py` / `probe_binance.py` / `live_check_adapters.py` | One-at-a-time serialized reachability probes (Stage 1 evidence, Actions runs 46155771441 / 46158929699). |
| v1 flat modules (`engine/`, `intelligence/`, `execution/`, `risk/`, `backtesting/`, `telegram_ui/`, `config.py`, `main.py`) | UNTOUCHED on this branch; the live v1 bot still runs on `main` from them. v2 never imports them. |

## 5. Security model

- **PAPER only, enforced twice.** `core/config.py:__post_init__` raises
  `RuntimeError("Live trading is not implemented. PAPER only.")` unless
  `TRADING_MODE=PAPER` and `LIVE_TRADING_ENABLED=false`; `run_paper_v2.py`
  refuses LIVE config at startup (verified Stage 13: `TRADING_MODE=LIVE`
  exits 1 with that RuntimeError). No live order-placement code exists;
  the suite greps the tree for order-API strings (v1 `test_engine.py`).
- **SURVIVOR supremacy.** Only `survivor_agent.py:341` ever emits
  `survivor_approved: True` (grep-verified Stage 13). EXECUTION accepts
  ONLY `order.approved` carrying that flag, through one entry point,
  for every order type/path; forged approvals are ignored and counted
  (`rejected_forgeries`). The prop-firm adapter sits AFTER SURVIVOR and
  can only veto, never approve, size, or close.
- **Signed approvals: NOT implemented — deliberate decision (Stage 13).**
  The bus is in-process and in-memory; every producer (the 13 agents,
  the panel bridge) runs in the same process under the same operator.
  A forged approval can only come from code already inside that
  process, which could call the execution code directly — a signature
  whose key lives in the same process adds key management and zero
  security. The guarantee therefore rests on the structural property
  above (single emitter, grep-verifiable) + the flag gate + the veto
  tests, which is sufficient for this deployment model. **Trigger for
  revisiting:** if the bus ever crosses a process or network boundary,
  or accepts order input from outside the process, a signed-approval
  scheme becomes mandatory before that deployment ships.
- **Telegram panel.** Auth by `TELEGRAM_AUTHORIZED_USER_ID` (env only;
  unset → nobody authorized, fail closed); strangers get SILENCE, no
  acknowledgement, no data; attempts are audit-logged. Token in
  `TELEGRAM_BOT_TOKEN` env only; the panel never holds it, never logs
  it (transport logs method names only), never stores it in state or
  the audit log. Rate limiting: 30 commands/user/60 s AND
  10/user/command/60 s. `/closeall` / `/shutdown` / `/restart` need a
  one-time 4-hex confirmation code (TTL 300 s, single-use, bound to
  the requesting user). Audit log JSONL at
  `state/predator/telegram_audit.jsonl` (gitignored, Stage 13 fix —
  it was NOT ignored before). The panel has no code path to an order,
  a fill, or a sizing decision; `/pause` / `/resume` map to the typed
  `risk.control` halt/resume (manual-resume-only semantics preserved).
- **Secrets.** None in the tree (Stage 13 scan + enforced test, see
  §9). Only env-var names and clearly-fake test values appear.
- **No live network in unit tests.** Adapters take injectable
  transports; probes are separate scripts run serialized, one at a
  time.

## 6. Telegram outage / relay behaviour

- The panel runs as an isolated asyncio task next to the engine;
  `run_panel` catches every transport failure, logs, backs off and
  retries; the notifier has its own retry loop (backoff 1 s doubling
  to 60 s; failed sends re-queued at the front, order preserved;
  per-kind rate limits). Proven (Stage 12): transport killed mid-run
  after a tick-71 fill — the engine kept trading (ticks 72→80), the
  entry notification queued, drained exactly once on reconnect, zero
  crashes.
- The engine starts WITHOUT Telegram (`--telegram` with no env vars
  prints `telegram: not configured — running WITHOUT Telegram`).
- **Persistence map — what survives a 6 h relay** (all under
  `state/predator/`, gitignored except the committed reports):

| State | Where | Proven |
|---|---|---|
| Learned state: logit weights/bias/LR schedule, EWZ normalizers, Platt incl. raw buffer, Hawkes/CUSUM state, `n_learned`, rolling windows, per-horizon heads + monitors + perps buckets, HMM params + normalizer + filter alpha | `state.db`: `core_lpi_<name>`, `core_mh_<name>`, `core_regime_<name>` | round-trip tests: identical predictions after reload |
| SURVIVOR: equity, peak, day-start, halt + reason, positions, error count, correlation matrix + source, halt/resume history | `state.db`: `core_survivor_<name>` (v2; v1 rows load with defaults) | halt + position + errors survive a fresh agent and still veto |
| EXECUTION: cash, fees, equity, peak, position, ledger, funding payments, working order (incl. GTC), impact window, fills, order sequence, rejected-forgery count, **close-all request (Stage 13)** | `state.db`: `core_execution_<name>` | relay tests: position relay, working-order relay, halt relay, CLI relay; close-request relay (Stage 13 test) |
| MEMORY patterns + rows | `memory.db` | CLI relay: memory_rows 130=130 |
| EVALUATOR outcomes, LOSS analyses + offsets (cumulative clamped ±0.5), prop-firm adapter state | `state.db`: `core_propfirm_<name>` etc. | relay proven incl. prop-firm |
| Raw market data | `state/predator/raw/` JSONL (one file/day, 256 MB rotation) | replay equality |
| Telegram audit log | `state/predator/telegram_audit.jsonl` | append-only JSONL, gitignored |
| Transient by design (never persisted) | Pending label queues, `resolved` deques (bounded by horizon), notifier queue, in-flight bus messages | documented; bounded |

## 7. Configuration reference

### Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `TRADING_MODE` | `PAPER` | Must be `PAPER`; anything else refuses to start. |
| `LIVE_TRADING_ENABLED` | `false` | Must be false; anything truthy refuses to start. |
| `INITIAL_CAPITAL` | `1000` | Simulated starting capital (USD). |
| `TELEGRAM_BOT_TOKEN` | — (unset) | Bot token, env only. Unset → panel disabled, engine runs alone. |
| `TELEGRAM_AUTHORIZED_USER_ID` | — (unset) | Comma-separated numeric user IDs. Unset → nobody authorized (fail closed). |
| `PROPFIRM_*` | — | Env-var overrides for prop-firm rules (see `propfirm.py:load_rules_from_env`); the YAML/JSON config file is the normal route. |
| `BINANCE_SPOT_WS` / `BINANCE_FUTURES_WS` / `BINANCE_FUTURES_REST` | Vision spot URL / empty / empty | v1 endpoints; futures default to EMPTY (spot-only unless explicitly configured — audit F-13 fix). |
| `SYMBOLS` | `BTCUSDT,ETHUSDT` | v1 symbol list (`.env.example`). v2 runtime is single-symbol (`--symbol`, default `BTCUSDT`). |

### Config files

| File | Purpose |
|---|---|
| `predator/config/propfirm_example.yaml` | EXAMPLE prop-firm values only — not any real firm's rules. Operator must check the firm's current official documentation and set `source` / `source_date`. |
| `predator/.env.example` | Placeholders only (token value is not token-shaped — enforced by test). Copy to `.env`; `.env` is gitignored. Never commit it. |
| `predator/requirements.txt` | See §9 for the dependency audit. |
| `predator/stage10_report.json` / `stage11_report.json` | Committed, regenerable backtest/validation reports (see §8). |

### `Config` (core) key defaults

Taker fee 0.0004, maker 0.0002; impact kappa 10 bps (uncalibrated);
latency 1 tick; horizon 30 ticks; max risk/trade 0.5%; max leverage
3.0; daily loss 3%; max drawdown 10%; min edge 1 bp; per-symbol
exposure 60%, total 150%, correlation-adjusted 100%; max slippage
15 bps; min fill fraction 0.5; max horizon disagreement 0.35;
error-halt threshold 5; feed-stale halt 60 s; GTC TTL 30 s (event
time); funding interval 28800 s (8 h, OKX).

## 8. What is proven — and what is NOT

Proven (all SYNTHETIC unless noted; exact numbers in `AUDIT.md`):

- Full decision path end to end on planted edges (BUY → approve →
  fill; halted → veto, zero fills), on every order path.
- Relay equality: relayed run == uninterrupted run (equity/cash/peak/
  drawdown/fees/funding/trades/fills/ledger/position/skill table).
- Calibration discipline (raw-only Platt, held-out acceptance),
  no-lookahead at engine + agent level, leakage guards that RAISE on
  constructed violations.
- Walk-forward (n=12000, 4 folds, 272 trades): win 0.6507, PF 1.5312,
  net +$379.97, MDD 7.03%; OOS (9600–12000): 158 trades, win 0.7722,
  PF 3.2767, net +$529.17. Monte Carlo MDD p5/p50/p95 3.11/4.57/7.26%.
  **The 90% win-rate objective is NOT met (0.65 pooled) — investigated,
  not forced.**
- Hawkes KEEP (re-confirmed Stage 10, margin +0.0640); CUSUM REJECT,
  PerpsPrior REJECT as trigger, perps features REJECT (twice),
  collinear learners REJECT. Shadow head: NOT promoted (see below).
- Prop-firm validation: sizing-compatible variant FAILED on trailing
  daily drawdown (5.06% > 5%) and saved $26.32 vs the unfiltered run.
- Telegram: all 25 commands + `/confirm` on live state, security
  properties, outage proof (see §6).

NOT proven — do not claim otherwise:

- **No real recorded data exists.** `state/predator/raw/` has never
  been populated by a live run. Every performance number is SYNTHETIC
  (deterministic generator, planted flow→price edge, seeds 1/2).
- **No live run has ever been made** (no live Telegram session either).
- **The trust gate has never been re-tuned on real data.** On the
  synthetic edge the real QUANT path essentially never trades (skill
  swings −0.10…+0.31, `trusted()` flaps); lifecycle evidence uses the
  injected-consensus pattern. The gate was NOT weakened.
- **Walk-forward fold instability is undiagnosed:** folds 0–1 strongly
  positive (+177/+269 $), folds 2–3 negative (−32/−34 $), fold 2 barely
  trades (5 trades in 2000 ticks). Fold-level stability must join the
  acceptance criteria before any real-data claim.
- **Shadow-head verdict flipped on regeneration (Stage 13):** the
  committed Stage 10 report said DO NOT PROMOTE (live +0.1142 vs
  shadow −0.7926, offset −4.7491 — the unbounded SafeUpdater walk).
  After the Stage 11 ±0.5 cumulative-offset bound, regenerating the
  report gives shadow +0.2121 vs live +0.1142 (margin +0.0979, offset
  clamped at −0.5). The bound works as intended — but the flip is on
  SYNTHETIC labels only, and promotion still requires real-data OOS
  confirmation (Stage 9 §15.7). **Do not promote on this evidence.**
- Assumed, not measured: correlation default 0.85; impact kappa
  10 bps; queue position is an approximation; the paper book
  replenishes between ticks (TWAP savings measured under that
  assumption); loss-classification thresholds are judgement, not
  fitted.

## 9. Dependencies, tests, launch

### Dependencies (`predator/requirements.txt`)

| Dependency | Role | Status |
|---|---|---|
| `python-telegram-bot>=21` | v1 `telegram_ui/` only (live bot on `main`). | Used (v1). v2 panel is stdlib-only — no F-01 crash class. |
| `python-dotenv>=1.0` | v1 `config.py` `.env` loading (optional import, try/except). | Used (v1). |
| `pytest>=8` | Test runner. | Used. |
| `numpy>=1.26` | `core/calibration.py`, `core/regime.py` (+ v1 HMM/features). | Used. |
| `websockets>=12` | Adapters (lazy import), probes, live check, v1 market data. | Used. |
| `aiohttp>=3.9` | Adapter REST transport (lazy import). | Used. |
| `pytest-asyncio>=0.23` | Async tests (`@pytest.mark.asyncio` in `test_data_layer.py`). | Used. |

All seven are used; none is unpinned in the sense of a missing
version — all carry `>=` minimums (audit F-19) with no lockfile.
That is a known reproducibility risk, recorded, not fixed here:
pinning exact versions is operator/CI work (a `requirements.lock`
generated on the deployment runner). No dependency is unused.
Resolved in the Stage 13 fresh venv: pytest 9.2.0, numpy 2.5.5,
python-telegram-bot 22.8, python-dotenv 1.2.4, websockets 17.4,
aiohttp 3.14.5, pytest-asyncio 1.5.0.

### Tests

Suite: `predator/tests/` (15 files, Stage 13: **350 tests**).
Run from the repo root AND from inside `predator/` — both must be
green; the harness is cwd-independent and proxy-proof (conftest
sanitizes bracketed-IPv6 proxy vars at collection time).

```bash
# from the repo root
python -m pytest predator/tests/ -q
# from inside predator/
python -m pytest tests/ -q
```

Stage 13 fresh-venv result (venv `~/workspace/pred-stage13-venv`,
pytest 9.2.0): **344/344 green from the repo root (142.5 s) AND
344/344 from inside `predator/` (143.7 s)** on the pre-Stage-13
code; **350/350 after the 6 new Stage 13 tests** (see
`DEVELOPMENT_STATUS.md` for the final numbers).

### Launch

See `predator/README.md` for the full install + launch instructions.
One-line summary:

```bash
cd predator
python run_paper_v2.py --mode synthetic --ticks 1500            # demo
python run_paper_v2.py --mode recorded --recording rec.jsonl     # replay
python run_paper_v2.py --mode live                                # OPERATOR ONLY
python run_paper_v2.py --mode synthetic --ticks 1500 --telegram   # + panel
python run_paper_v2.py --mode synthetic --ticks 1500 \
    --propfirm config/propfirm_example.yaml                       # + prop-firm
```

Stage 13 launch evidence (clean state dirs, fresh venv): synthetic
1500 ticks exit 0 (0 trades, equity 1000.0 — the untrusted QUANT path
correctly does not trade on the synthetic edge); recorded 130 s
replayed twice, identical (0 trades, equity 1000.0); relay 86 + 44
(skip 86) exit 0; `--telegram` with no env vars prints "not
configured — running WITHOUT Telegram", exit 0; `--propfirm` example
exit 0; `TRADING_MODE=LIVE` exits 1 with `RuntimeError: Live trading
is not implemented. PAPER only.` Backtest runners regenerate both
committed reports, exit 0 (Stage 10 report changed: shadow-head flip,
see §8).

## 10. Known limitations + open items (honest list)

Deferred, with the reason — none of these is silently dropped:

1. **Real-data run / trust-gate re-tune (the big one).** No live run
   ever made; no recordings; the gate re-tune procedure is written
   and exercised on synthetic ticks only (`run_paper_v2.py --mode live`,
   then `run_backtest_stage10.py --retune-only`). Operator decision.
2. **Multi-day prop-firm validation.** The synthetic run spans one
   event-time day, so min-trading-days and consistency cannot be
   measured non-trivially. Needs a multi-day backtest or real
   recordings.
3. **Real-firm rules loading.** Template is EXAMPLE-only by design.
   Loading a real firm's published rules is operator work (check
   current official docs, set `source`/`source_date`).
4. **OOD swap-in in the LOSS agent.** Wiring exists and is tested
   (`head_ewz_reference`); the runtime swap waits for real entries
   in volume (Stage 10 item).
5. **Correlation 0.85 assumed; impact kappa 10 bps uncalibrated;
   queue position an approximation.** All need real fills / real data.
6. **MEMORY linear-scan index past ~100k rows.** Per-tick cost grows
   with row count (~4.7 ms/tick at 300 rows, ~11 ms/tick at 1500).
7. **Walk-forward fold instability diagnosis** (fold 2 near-silence).
8. **Perps re-test needs a collinearity-capable learner.** Both
   candidates rejected in Stage 10 — record, don't redo without a new
   learner idea. Perps features stay OFF by default.
9. **No funding timer** (funding accrues only on Funding events);
   **per-adapter → head `data_ok` mapping** (feed health is per-feed;
   the mapping to heads is not wired); **multi-symbol support**
   (runtime is single-symbol); **ARBITER cannot yet request
   limit/TWAP orders** (`decide_full` emits no `order_type`;
   ExecutionAgent defaults to market — limit/TWAP only via direct
   `order.approved`).
10. **Signed-approval scheme: NOT implemented, by decision** (see §5
    — in-process bus, no external producer; revisit if the bus ever
    crosses a process/network boundary).
11. **No lockfile** (deps are `>=` minimums; see §9).
12. **True per-order cancel tracking is impossible** from the available
    public feeds (no OKX/Bybit WS topic exposes per-order add/cancel
    events) — `cancel_proxy` only, labelled as such.
13. **No live Telegram session has ever been run** (panel proven
    against MockTransport + the real runtime only).

Fixed in Stage 13 (were open): close-request flag persistence
(`core_execution_<name>` state, relay-proven by test); Telegram audit
log gitignore (was claimed ignored, was not — now enforced by test).
