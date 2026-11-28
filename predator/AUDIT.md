# PROJECT PREDATOR v2 — STAGE 0 AUDIT (Part 2 of the mission)

- **Branch:** `predator-v2` (base `e8160e1`); live v1 on `main` untouched.
- **Auditor:** Stage 0 subagent, 28 Nov 2026.
- **Scope:** every file under `predator/` (2,387 lines incl. tests: 15 source modules + 2 test files + MISSION.md / DEVELOPMENT_STATUS.md / README.md / config / probe). No v1 source was modified in this stage.
- **Method:** full read of all files; test suite run twice (see §1); targeted runtime probes for the claims in §4–§5 (HMM fit cost, Platt bug, drawdown reset, warm-up arithmetic); `grep` for secrets and for dead persistence paths. No network probes were run (Stage 1's job).

---

## 1. Test baseline (measured, not claimed)

Venv built from `predator/requirements.txt` (`/tmp/pred-audit-venv`, Python 3.12.3, pytest 9.2.0, python-telegram-bot ≥21, numpy ≥1.26).

| Run | Command | Result |
|---|---|---|
| A (as specified in the task) | `cd ~/workspace/python-unlimited && python -m pytest predator/tests/ -q` | **21 passed, 4 failed, 70.9 s** |
| B (from inside `predator/`) | `cd predator && python -m pytest tests/ -q` | **23 passed, 2 failed, 69.0 s** |
| C (from inside `predator/`, proxy env vars unset) | `env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u all_proxy -u no_proxy -u NO_PROXY python -m pytest tests/ -q` | **25 passed, 0 failed, 69.0 s** |

The 4 failures in run A are **all harness/environment artefacts, not product bugs** — but two of them are real findings (F-01, F-02):

- `test_core.py::test_no_network_or_exchange_code_in_execution` (run A only): opens relative path `execution/paper_executor.py` (`tests/test_core.py:19`) — `FileNotFoundError` when pytest runs from the repo root. The suite is cwd-dependent.
- `test_engine.py::test_no_real_order_endpoints_anywhere` (run A only): globs `**/*.py` from cwd (`tests/test_engine.py:21`) and skips only paths starting with `tests/`; from the repo root it scans `predator/tests/test_engine.py` itself, which contains the forbidden strings **inside the test's own tuple literal**. Self-matching guard.
- `test_core.py::test_bot_commands_use_real_state` and `test_bot_gate_rejects_strangers` (runs A and B): `httpx.InvalidURL: Invalid port: ':1]'` raised inside `Application.builder().token(...).build()` (`telegram_ui/bot.py:39`). Root cause: python-telegram-bot's httpx client parses the process proxy environment at construction time, and this VM's `no_proxy` contains bracketed IPv6 entries (`[::1]`, `[fd8b:4f84:7d32:99::1]` …) that httpx's URL parser chokes on. Unsetting the proxy variables makes both tests pass. **This is a real deployment risk, not just a test quirk** — see F-01: any host whose environment carries such `no_proxy` entries (GitHub Actions runners set proxy vars) will crash `PredatorBot` construction at startup, before the engine can do anything. Fix in Stage 13 (or Stage 12): build the Telegram `Application` with `trust_env=False` / an explicit `HTTPXRequest`, and add a test that constructs the bot with hostile proxy env vars set.

**Baseline for v2: 25/25 pass when run from `predator/` with a clean proxy environment; 21/25 when run from the repo root as the task specifies.** The v2 suite must be cwd-independent and proxy-proof (Stage 13).

Test duration (~69 s) is dominated by the synthetic 4 h / 6 h backtests; acceptable, but it will grow — split unit vs. integration runs in v2.

---

## 2. Secrets / hardcoded credentials

`grep -rniE` for `token/api[_-]?key/password/secret = "..."` and for Telegram token patterns (`[0-9]{9}:[A-Za-z0-9_-]{30,}`) across `predator/` (`.py`, `.md`, `.txt`, `.example`): **no matches, no secrets in code or repo.** Token flows only through env vars (`config.py:38`); `Config.__repr__` redacts it (`config.py:12-14`); the bot module never logs request URLs (`telegram_ui/bot.py:1-3`). `.env.example` contains placeholders only; `.gitignore` excludes `.env`, `data/`, `logs/`. **Clean.**

---

## 3. What v1 gets right (keep it)

- **Paper-only by construction.** `config.py:28-31` raises `LiveTradingForbidden` for anything but `PAPER` + live-off; the test suite greps the whole tree for order-API strings (`tests/test_engine.py:20-27`); the executor contains no network code (`tests/test_core.py:17-20`). This guard must survive every v2 stage.
- **Single event path: live == replay == backtest** (`engine/events.py`, `backtesting/backtest_engine.py:8-22`). The engine consumes `Event`s on event time, never wall clock, in the hot path. This is the correct architecture and v2 keeps it.
- **Causal execution simulator.** Orders activate at `t + latency` and can only fill against books with `ts >= activation` (`execution/paper_executor.py:57-60, 76-79`); resting limits fill only on a strict trade-through (`:90-97`); fills walk real depth capped by a participation rate (`:99-112`); fees/slippage are charged and visible (`:114-121`). No lookahead in fills.
- **Honest confidence gate.** Brier skill vs. a slow naive baseline, paired t-statistic with **overlap-adjusted effective sample size** (`intelligence/prediction_engine.py:230-251`) — the code explicitly corrects for the fact that forecasts every 10 s with a 300 s horizon overlap. The null-market test proves the gate holds: on a pure random walk the engine makes **0 trades** (`tests/test_engine.py:33-38`). This is the strongest part of v1.
- **Skill evaluation is leakage-free in the narrow sense.** In `resolve()` (`prediction_engine.py:198-226`) the (model, baseline) Brier pair for a prediction is recorded **before** any model learns from that prediction, and learning uses only the feature vector stored at forecast time. Labels use only data after the horizon.
- **Restart-safe portfolio.** Fills are persisted in SQLite with idempotent replay (`engine/portfolio.py:15-22, 44-52`); position meta survives (`engine/trading_engine.py:39-52`); restart test passes.
- **Telegram never stops the engine.** Notifier is an async queue with retry (`telegram_ui/notifications.py:19-44`); the bot reconnects with backoff (`telegram_ui/bot.py:130-155`); every command passes auth + rate limit + audit log (`:47-52`); dangerous commands need a one-time code (`telegram_ui/authentication.py:28-40`).
- **Backtesting toolbox is unusually complete for a prototype:** walk-forward with embargo (`backtesting/validation.py:11-29`), Monte Carlo (`:32-45`), deflated Sharpe (`:54-59`), parameter sweep (`:62-64`).

---

## 4. Findings

### HIGH

**F-01 — `PredatorBot` construction crashes on hostile proxy env vars (startup-killer).**
`telegram_ui/bot.py:39` → httpx parses `HTTP(S)_PROXY` / `NO_PROXY` at `Application.build()`; bracketed IPv6 `no_proxy` entries (`[::1]`) raise `httpx.InvalidURL: Invalid port: ':1]'`. Measured: 2/25 tests fail on this VM because of it; the same failure would kill `main.py` at startup on any host with such env vars. Fix: `trust_env=False` / explicit `HTTPXRequest`, plus a regression test with hostile env vars. (Stage 12/13.)

**F-02 — Drawdown and daily-loss budgets silently reset on every restart.**
`engine/portfolio.py:36-38` (`_reset`): `peak = initial`, `max_dd = 0.0`, `day_start_equity = initial`. Fills are replayed, but peak/drawdown/day-start are **not** persisted. Measured: a portfolio at −2.04% drawdown shows `max_dd = 0.0%` after a replay-restart on the same DB, with `peak` back at 1000. The system restarts every ~6 h by design, so a bot can lose 9.9%, restart, and get a fresh 10% drawdown budget — the 10% limit in `risk/risk_manager.py:24` is restart-renewable. Same for the 3% daily-loss limit. Fix: persist `peak`, `max_dd`, `day_start_equity` (+ date) in `paper.db` and restore them; add a test that restarts mid-drawdown and asserts the halt still triggers. (Stage 8, SURVIVOR.)

**F-03 — No learned state survives a relay: the bot re-warms for ~3 h out of every 6 h.**
Nothing persists the OFI logit weights (`prediction_engine.py:35-56`), Platt parameters (`:136-163`), skill pairs / baseline rates (`:165-168`), or the HMM (`intelligence/regime_detection.py:79-84` saves a JSON that **nothing ever loads** — `from_dict` at `:58-64` has zero callers, verified by grep). Measured warm-up arithmetic (all from the code's own constants):
- Regime: 2,000 samples × 5 s tick = **10,000 s ≈ 2.78 h** before the first non-`UNKNOWN` regime (`regime_detection.py:94-104`; `trading_engine.py:23`).
- Skill gate at h=300: `n_eff = n / (300/10) = n/30 ≥ 30` → **n ≥ 900 resolved forecasts × 10 s cadence = 9,000 s ≈ 2.5 h + 300 s resolution lag** (`prediction_engine.py:230-251`).
- OFI confidence ≥ 0.40 needs `n ≥ 200` resolved samples (`:103`: `n/(n+300)`).
So in a 6 h run the bot can trade only in roughly the second half, and every relay discards all accumulated skill. This is the single biggest v2 blocker and the reason MISSION constraint 4 exists. Fix: versioned model-state persistence (weights, normalizer stats, Platt a/b, skill-pair buffers, baseline counts, HMM params + normalizer) to `state/predator/models/` on a schedule + on shutdown, restored at startup. (Stage 1/2, then 8.)

**F-04 — Down-side Platt calibrator trains on its own calibrated output.**
`prediction_engine.py:184-186`: `forecast()` stores `raw_p_up` in `meta` but overwrites `p_down` in place with the calibrated value. `resolve()` (`:214-215`) then feeds `raw_p_up` to the "up" calibrator but the **already-calibrated** `p_down` to the "down" calibrator. Verified at runtime: `raw_p_down` is never stored. The down-calibrator therefore fits a mapping from its own outputs to labels — a feedback loop that can drift and silently corrupt `p_down`, which feeds the ensemble, the edge gate and the exit flip. Fix: store `raw_p_down` alongside `raw_p_up` and use it in `resolve()`. One-line fix, add a unit test asserting calibrator inputs are raw. (Stage 3.)

**F-05 — The forced-flow model is half dead in the deployed spot-only configuration, and its priors are unvalidated.**
`intelligence/prediction_engine.py:107-133`: weights are hand-set, documented as such (`:111`). In spot-only mode (the only mode that runs — futures are 451'd) funding/OI/liquidation events never arrive, so `liq_sell_ratio ≈ 0`, `funding_z = 0`, `oi_chg_5m = 0`: the `exhausted` branch (`:121`) can never fire and the cascade score is driven only by Hawkes-n and flicker. Worse, the "forced" model can **never trigger a trade alone**: its confidence is a constant `0.3` (`:127`) while `conf_min = 0.40` (`intelligence/signal_engine.py:16, 78`). It can only veto (cascade gate) or dilute the ensemble. Fix: either give the forced model a real confidence (or drop the confidence gate for it), and validate every prior weight against resolved outcomes (skill per term) before v2 trusts it. (Stage 2/3.)

**F-06 — `RiskManager.evaluate` mixes wall clock into event time; daily-loss limit is broken in backtests.**
`engine/trading_engine.py:123` calls `risk.evaluate(pf, marks)` → `portfolio.equity(marks)` with `now=None` → `portfolio.py:83` falls back to `time.time()`. The day rollover therefore uses the **wall-clock** day, while the engine runs on event time. In a multi-day backtest (synthetic events are dated 2023) the day never rolls, so `day_start_equity` never resets and the 3% daily-loss limit is effectively untestable. Fix: thread event time through `evaluate()`/`equity()` everywhere; add a backtest asserting a daily halt fires on synthetic data. (Stage 8/10.)

**F-07 — Halt is latching with no reset path; a halted bot can only be revived by a restart — which also resets the budgets (F-02).**
`risk/risk_manager.py:20-28, 56-59`: once `halted_reason` is set, `resume()` always refuses ("manual reset required") yet no reset method, command, or procedure exists. The only escape is a process restart, which (F-02) also wipes the drawdown that caused the halt. So the halt is simultaneously unrecoverable **and** evadable by accident. Fix: explicit SURVIVOR reset procedure (Telegram `/reset` with confirmation + audit log, or a fresh-day auto-reset for the daily-loss halt only), with drawdown state persisted (F-02). (Stage 6/8.)

### MEDIUM

**F-08 — Models are pooled across symbols; features are not notional-normalized.**
`PredictionEngine.models` is keyed by horizon only (`prediction_engine.py:163-168`): BTC and ETH share one logit. But `ofi_norm` (`intelligence/features.py:124`) divides raw quantity deltas by top-of-book quantity — a 0.5 BTC flow and a 0.5 ETH flow are treated identically despite ~20× notional difference. Regime is per-symbol, predictions are not. Decide deliberately in v2: per-symbol heads vs. pooled with notional-normalized features. (Stage 2/3.)

**F-09 — The "limit" entry is effectively a market order.**
`signal_engine.py:95`: `limit_px = ask * (1 + 2 bps)` — above the ask, so it crosses on arrival and pays taker (`paper_executor.py:86-89`). The resting-limit logic is near-dead code for entries; the 5 s expiry (`trading_engine.py:154`) almost never binds. Either price limits honestly (at/below best, accepting non-fills) or call it a market order and model the cost as such. (Stage 7.)

**F-10 — No multiple-testing correction on the trust gate.**
Four candidates (2 models × 2 horizons) are each tested at t ≥ 2 with no correction (`prediction_engine.py:242-251`). With 4 chances, the family-wise false-positive rate is materially above the nominal ~2.5%. Minor at this scale, but the 90%-win-rate research (Part 3/12) will add many more candidates — adopt a Bonferroni/Holm or false-discovery control when the model zoo grows. (Stage 3/10.)

**F-11 — Sharpe/Sortino on the 60 s equity curve is inflated by construction.**
`backtesting/performance.py:19-29`: returns are computed on a curve sampled every 60 s while trades are sparse — most 60 s returns are exactly 0, which deflates volatility and inflates Sharpe; annualization assumes iid 60 s returns (`ppy = 525,600`). Any Sharpe reported from this function overstates risk-adjusted performance. Fix: compute Sharpe on trade returns and/or daily bars, and report it alongside the deflated Sharpe (`validation.py:54-59`) that already exists. (Stage 10.)

**F-12 — `PaperExecutor.orders` is never pruned; `open_orders()` is O(all orders ever) per book.**
`execution/paper_executor.py:52, 71-73`: filled/cancelled/expired orders accumulate in memory for the whole run and are scanned on every book event (10 books/s/symbol). Negligible in a 6 h run with few trades, but a real leak for a long-lived or high-frequency v2. Prune terminal orders (keep an index of open ones). Same pattern, smaller: `predictions` table (`prediction_engine.py:211`) and `equity` table (`trading_engine.py:146`) grow unboundedly (~52k prediction rows/day at 3 models × 2 horizons × 6/min) with no retention policy. (Stage 7/8.)

**F-13 — Futures/OI failure is silent and the code defaults point at the dead endpoints.**
`main.py:33-34`: if `BINANCE_FUTURES_WS` / `BINANCE_FUTURES_REST` are absent from the environment, the defaults are `fstream.binance.com` and `fapi.binance.com` — both HTTP 451 from US runners. The OI loop then fails every 15 s forever at `log.debug` (`engine/market_data.py:94-106`), and the futures WS reconnects forever with backoff. `.env.example` sets them empty (safe), but the code default is the trap. The watchdog also only checks spot staleness (`market_data.py:108-113`): futures death produces no alert and no `healthy=False`. Fix: default futures endpoints to empty (spot-only unless explicitly configured); surface per-feed health. (Stage 1.)

**F-14 — No sequence validation, no duplicate detection, mixed clocks.**
`market_data.py:12-22`: book events are stamped with wall-clock `now`, trades with exchange time `d["T"]` — two clocks in one stream. Depth snapshots carry no `lastUpdateId` check, aggTrades no dedup by trade id, and `_emit` (`:66-74`) writes to the recorder **before** the queue — on `QueueFull` the recorder holds events the engine never saw, so replay ≠ live. Add: single clock source (exchange ts where available, else ingest ts, recorded explicitly), sequence/gap counters, and drop-or-record consistently. (Stage 1.)

**F-15 — HMM fit blocks the event loop; regime model never refits.**
`RegimeDetector.fit` (`regime_detection.py:79-84`) runs 40 EM iterations synchronously inside `tick()` — measured **0.83 s** for 2,000×3 on this VM (1.5 CPU). During that window no book is processed. After the first fit the model is frozen forever (buffer stops growing, `:94-104`) — no drift adaptation. Also `GaussianHMM.step` (`:49-51`) computes `_logB` **twice** per call. Fix: fit off-loop / in executor, scheduled refits with a forgetting factor, and cache the log-likelihood. (Stage 2.)

**F-16 — Test suite is cwd-dependent and has coverage holes.**
Runs A vs. B (see §1). Untested: regime detector (fit/step), feature engine (OFI/Hawkes/flicker values), prediction skill/significance math, Platt acceptance, executor expiry path, WS reconnect, recorder day rollover, config edge cases (bad `INITIAL_CAPITAL`, non-numeric user id), risk resume/reset, portfolio day rollover. The walk-forward test (`tests/test_engine.py:104-108`) is named "no_trades_before_embargo" but asserts only window bounds. (Stage 13; add tests in each stage.)

### LOW

**F-17 — `Recorder` flushes every 500 events with no fsync** (`market_data.py:43-49`): a crash loses up to 500 events; raw depth20+aggTrade for 2 symbols is ~2–3 GB/day, which is why raw is kept ephemeral — v2 needs decimation or a compact binary format before raw replay is practical. (Stage 1.)
**F-18 — `Notifier` drops messages silently past 500 queued** (`telegram_ui/notifications.py:15-16`); audit log has no rotation (`telegram_ui/authentication.py:21-27`); `Authenticator.rate_ok` is global, not per-user (`:14-19`) — with a single authorized user this is fine. (Stage 12.)
**F-19 — `requirements.txt` uses open minimums (`>=`) with no lockfile** — reproducibility risk on runners; `pytest-asyncio` is listed but unused. Pin in v2. (Stage 13.)
**F-20 — `main.py` exits if Telegram is unconfigured** (`:17-18`): the engine cannot run headless, although the mission requires the engine to survive Telegram outages. Startup should degrade to engine-only with a loud log. Also `main.py:65` re-execs on restart — acceptable, but it re-runs all warm-up (see F-03). (Stage 12/13.)
**F-21 — `Portfolio.equity` marks positions at the bid** (`trading_engine.py:62`) — conservative and fine — but `unrealized()` uses cost basis including fees while `exposure()` uses marks; consistent enough, just note it for the v2 ledger spec.
**F-22 — `synthetic.py` funding events fire every tick (0.25 s)** with a 60 s sampler — harmless; and `walk_forward` replays from t0 per fold (O(folds × n)) — fine at this scale.

---

## 5. Targeted assessments (task §4)

### 5.1 Confidence gate — sound, with the two caveats above
Statistically the best-designed part of v1: Brier skill vs. a deliberately slow baseline, overlap-adjusted effective n, t ≥ 2, ≥30 effective samples, ≥0.005 skill (`prediction_engine.py:222-251`). No leakage in the pair recording (evaluated pre-update, §3). Caveats: no multiple-testing correction (F-10) and the gate measures **calibrated** probabilities while one calibrator is fed its own output (F-04). The gate is also slow by design: ~2.5 h to first trust at h=300 — acceptable for research, fatal if combined with the 6 h relay reset (F-03).

### 5.2 Execution simulator — causal and honest, with stated limits
Fills are causal (latency activation, book-ts gating), partial fills and queue participation are modeled, maker/taker fees are charged, limit-resting requires a strict trade-through. Honest gaps: fixed 0.25 s latency (no jitter), fixed 1 bp extra slip (no volatility scaling), no market-impact model beyond the depth walk, resting-fill quantity uses full through-depth rather than traded volume (mildly optimistic, `paper_executor.py:94-97`), no funding, no partial-fill randomness, no order-book queue position. All acceptable for v1; Part 9 requires impact/latency/funding models in v2 (Stage 7).

### 5.3 OFI / logit feature pipeline — causal, one weak estimator
Every feature at time t uses only events with ts ≤ t (`features.py` docstring, verified by reading `_book`/`_trade`/`snapshot`). OFI follows Cont–Kukanov–Stoikov at top of book. Weak points: the Hawkes branching ratio is a Fano-factor moment approximation, not an MLE fit (docstring admits it, `features.py:131-136`); flicker nets traded volume against vanished depth but trades can occur off the top-5 levels, so it over-subtracts; `liq_base_*` EWMAs use an arbitrary +1000.0 floor in the ratio denominators (`:150-151`); `ofi`/`trades` deques have no `maxlen` (pruned only in `snapshot`, `:24-26, 113-120` — safe as long as `snapshot` runs every tick, fragile if it stalls).

### 5.4 HMM regime — correct filtering, frozen model, long warm-up
Online use is forward filtering only (causal, `regime_detection.py:49-51`). States ordered by volatility. Before ~2,000 samples the regime is `UNKNOWN` and **no trading is possible** (`signal_engine.py:70`: `allowed_regimes = ("QUIET", "ACTIVE")`). The model is fit once on the first 2,000 samples and never refit; the fit blocks the loop for ~0.83 s (measured). Saved JSON is never reloaded (F-03). `xi` computation can divide by zero if a scaling factor `c[t]` is 0 (`regime_detection.py:44`) — unguarded edge case.

### 5.5 Forced-flow priors — hand-set, unvalidated, half-dead in production
See F-05. No term has ever been validated against resolved outcomes. The skill gate is the only thing standing between these priors and real trades, and the confidence gate (`0.3 < 0.4`) currently neuters the model entirely as a standalone trigger.

### 5.6 State persistence — exactly what survives a 6 h relay
| Survives (SQLite `paper.db` + `pos_meta` + `equity` + `predictions.db`) | Lost (in-memory only) |
|---|---|
| Fills, cash, positions, realized P&L, trade ledger, position meta (stop/tp/reason/regime), equity curve, prediction log | OFI logit weights + normalizer stats, Platt a/b + buffers, skill-pair buffers, baseline base rates, HMM params + normalizer + buffer, `RiskManager.halted_reason`/`paused`, open/pending orders, `Notifier` queue, `last_feat`/`last_fc`/`last_regime` caches, peak / max_dd / day-start equity (F-02) |
Open orders are not persisted at all (README admits it): a relay mid-trade leaves the position open with its meta but no working exit order until the next tick's `_manage` re-evaluates — acceptable for 5 s ticks, but a restart during a fast move has no stop in the market (there is never a real stop order; stops are synthetic checks in `_manage`, `signal_engine.py:109-119`).

### 5.7 Failure modes
- **Binance Vision drops:** spot WS reconnects with backoff (`market_data.py:76-92`); watchdog marks unhealthy after 15 s (`:108-113`); entries blocked via `data_ok` (`trading_engine.py:147-150`); open positions keep being managed against the **last** book (stale marks — exits may trigger late or not at all). No alert distinguishes "feed down" from "quiet market".
- **Telegram dies:** engine unaffected; notifier queues up to 500 messages then drops oldest (`notifications.py:15-16`); bot reconnects with backoff. `/resume` is blocked while the feed is unhealthy (`telegram_ui/bot.py:121-122`). Startup without Telegram configured is fatal (F-20).
- **WS reconnects mid-trade:** orders are in-memory; a reconnect does not cancel them. On re-subscribe the combined stream resumes; missed books/trades during the gap are simply absent (no gap detection, F-14). A limit order resting across a gap can fill on the first post-reconnect book — correct behavior, but the fill price may gap through the stop.
- **Process crash / relay:** positions + meta survive; learned state does not (F-03); halt state does not (F-02/F-07); pending orders vanish.

### 5.8 Missing for the v2 mission (gap map vs. MISSION.md)
| Mission part | Status in v1 |
|---|---|
| SOLUSDT (Part 6) | Absent — symbols are env-configurable, but no SOL-specific handling; pooled models (F-08) would misprice it |
| Perps: funding / OI / liquidations / mark price | Parsed (`market_data.py:24-32`) but **dead**: fapi/fstream are 451 from US runners; OI loop fails silently (F-13); funding payments not modeled (spot-only) |
| Bybit / OKX adapters | Absent — single hard-coded Binance parser; no exchange abstraction |
| Multi-horizon prediction | Two horizons exist (60/300) but **decisions use only h=300** (`signal_engine.py:11, 61-63`); no very-short / intraday / multi-hour horizons, no per-horizon confidence intervals |
| Calibration | Platt exists but has the F-04 bug and no monitoring/alerting on calibration drift |
| Walk-forward backtesting | Exists as a module (`backtesting/validation.py`) but never wired to real data; no OOS evaluation on live recordings yet |
| ARBITER / SURVIVOR separation | Proto-forms only: `DecisionEngine` ≈ arbiter, `RiskManager` ≈ survivor, but no agent interfaces, no structured messages, no independent veto path (SURVIVOR is consulted, not authoritative over the decision path) |
| Prop-firm adapter | Absent — limits are hard-coded dataclass defaults (`risk/risk_manager.py:5-11`) |
| LPI / multi-agent (Parts 3–4) | Absent — one OFI logit + one hand-set prior + one HMM |
| Learning from losses (Part 11) | Absent — no error analysis, no loss attribution, no model monitoring |
| Opportunity discovery / evaluation (Part 5) | Partial — gates exist but no opportunity object, no expected excursion / time-to-target / invalidation-probability estimates |

---

## 6. Architecture plan for v2

### 6.1 Module layout (keep / replace / rewrite)

```
predator/
  config.py                  KEEP (extend: per-exchange endpoints, model-state paths; validate values)
  main.py                    REWRITE (supervision: feed/engine/telegram as independent tasks; engine-only degrade)
  data/                      NEW — exchange-independent layer (Stage 1)
    base.py                  ExchangeAdapter ABC: subscribe(), normalize() -> Event, health()
    binance.py               Binance Vision spot (keep parse_spot); fapi/fstream optional, disabled by default
    bybit.py / okx.py        NEW — public WS/REST; reachability probed in Stage 1 (see §6.2)
    feed.py                  Feed supervisor: multi-adapter, reconnect, sequence/gap detection, single clock
    recorder.py              from market_data.Recorder: rotation + retention + compact format
    replay.py                from market_data.replay: deterministic replay + speed control
  engine/                    KEEP structure, harden
    events.py                KEEP (+ sequence no., ingest ts, source exchange)
    market_data.py           DELETE (split into data/)
    portfolio.py             KEEP + persist peak/max_dd/day-start (F-02) + perps margin/positions later
    trading_engine.py        KEEP + event-time threading into risk (F-06) + model-state save/load hooks
  intelligence/              REWRITE in place
    features.py              KEEP + notional normalization (F-08) + per-symbol state + bounded deques
    prediction_engine.py     REWRITE: per-symbol or normalized pooled heads; fix Platt down bug (F-04);
                             multi-horizon (15s/60s/300s/900s/3600s); calibration monitoring
    regime_detection.py      KEEP HMM + scheduled refit off-loop + persistence (F-03/F-15)
    signal_engine.py         KEEP as ARBITER core (Stage 6) + opportunity object (Stage 5)
    lpi/                     NEW (Stage 2): latent-pressure features, Hawkes MLE, change-point, LPI registry
  agents/                    NEW (Stage 4): RADAR, HUNTER, FLOW, LIQUIDITY, QUANT, MACRO, MEMORY,
                             PREDICTOR, EXECUTION, ARBITER, SURVIVOR — quant modules, async, typed messages
  execution/                 KEEP + impact/latency-jitter/funding/partial-fill models (Stage 7)
  risk/                      KEEP + SURVIVOR authority + prop-firm adapter (Stages 6, 11)
  backtesting/               KEEP + real-data replay, leakage guards, regime-split reports (Stage 10)
  telegram_ui/               KEEP + full Part 14 command list + proxy-proof construction (F-01) (Stage 12)
  state/                     NEW — model-state persistence (Stage 1/2): versioned JSON/SQLite, atomic writes
  tests/                     REWRITE harness: cwd-independent, proxy-proof, unit + integration split (Stage 13)
```

**Keep:** event-driven core, paper executor discipline, confidence-gate philosophy, portfolio replay, backtesting toolbox, Telegram auth/confirmations.
**Replace:** `market_data.py` (split), prediction engine internals (Platt bug, pooled heads), regime lifecycle.
**Rewrite:** `main.py` supervision, data layer, agent layer, execution realism.

### 6.2 Data layer given the 451 constraint
- Binance Vision spot stays the primary live source (proven: 196 book + 48 trades / 20 s in the 28 Nov smoke test, per MEMORY.md).
- **Stage 1 first task (do not run now): probe Bybit + OKX public WS/REST reachability from a GitHub Actions runner** — same method as `probe_binance.py` (REST ping + one WS message each, serialized). Outcomes decide the design:
  - *Bybit/OKX reachable* → perps data layer on Bybit/OKX (funding, OI, liquidations, mark price), Binance spot as the price anchor; design the adapter interface exchange-agnostic from day one.
  - *Neither reachable* → perps stay dead on Actions; v2 runs spot-only on runners and the full perps bot is explicitly a non-US VPS deployment (say so in the README); backtests then use downloaded historical perps data instead of live streams.
- Design for graceful degradation regardless (MISSION constraint 3): every adapter reports health; the engine starts with any subset of feeds; missing perps features degrade to 0 with a logged warning, never a crash; `data_ok` becomes per-feed.
- Raw persistence: keep gzip JSONL for now but decimate depth (top-5 @ 250 ms is enough for the OFI model) or move to a compact columnar format before the raw volume (~2–3 GB/day at full rate) makes replay impractical.

### 6.3 Persistence design for learned state
- One versioned directory `state/predator/models/` (committed back per run, like `paper.db`): `ofi_<sym>_<h>.npz` (weights, normalizer mean/m2/n, lr state), `platt_<h>_<model>_<side>.json` (a/b/version), `skill_<h>_<model>.json` (pair buffer, capped), `baseline_<h>.json` (counts), `regime_<sym>.json` (HMM + normalizer, via the existing `from_dict` — wire it up), `risk_state.json` (peak, max_dd, day-start equity + date, halt state).
- Save on a schedule (every 15 min event time) + on graceful shutdown + on halt; load at startup with schema version check and fallback to fresh state (never crash on a corrupt file).
- Atomic writes (tmp + rename); never commit raw market data.
- Open orders: persist working orders too (id, side, qty, limit, expiry) so a relay can re-attach them instead of leaving a position unmanaged.

### 6.4 Test strategy
- Cwd-independent: all file access via `pathlib` relative to the test file or `tmp_path`; run the suite from repo root in CI.
- Proxy-proof: bot-construction test with hostile `NO_PROXY`/`HTTP_PROXY` set (F-01 regression).
- Split: `tests/unit/` (fast, <10 s: executor, portfolio, risk, features, Platt, gate math) vs. `tests/integration/` (synthetic backtests, walk-forward; keep ~70 s budget).
- New coverage per stage: regime fit/step, Platt raw-input invariant, drawdown-across-restart (F-02), event-time daily halt (F-06), halt reset procedure (F-07), multi-horizon calibration, adapter contract tests (same normalized events from all exchanges), leakage guards (train/test embargo assertions that actually assert trades).
- Never fabricate: every performance claim cites a run id / seed / command.

### 6.5 Order of stages 1–13 (with dependencies spotted by this audit)
1. **Stage 1 — Data layer.** FIRST: probe Bybit/OKX from a runner. Then adapters + feed supervisor + recorder/replay + clock/sequence discipline (F-13, F-14, F-17). **Blocks:** everything that needs perps data (Stages 2, 3, 7). Prerequisite: decide VPS-vs-runner for perps based on the probe.
2. **Stage 2 — LPI engine.** Fix feature normalization (F-08), Hawkes MLE, refit regime off-loop (F-15), persist learned state (F-03) — persistence lands here, not later, because Stages 3–8 all depend on it. Validate forced-flow priors term by term (F-05).
3. **Stage 3 — Prediction engine.** Fix Platt down bug (F-04); multi-horizon; per-horizon calibration monitoring; multiple-testing control (F-10); forced-model confidence (F-05). **Depends on:** Stage 2 persistence.
4. **Stage 4 — Agents.** Module skeleton + message bus; RADAR/HUNTER/FLOW/LIQUIDITY/QUANT/MACRO/MEMORY/PREDICTOR/EXECUTION. Keep v1's decision path working behind the new interfaces — no big-bang cutover.
5. **Stage 5 — Opportunity discovery + evaluation.** Opportunity objects (prob, expectancy, excursions, time-to-target, invalidation, costs, uncertainty).
6. **Stage 6 — ARBITER + SURVIVOR.** SURVIVOR gets absolute veto + its own persisted state (F-02, F-07); halt reset procedure with Telegram confirmation + audit.
7. **Stage 7 — Execution engine.** Impact, latency jitter, funding, queue position, partial-fill realism (F-09, F-12); prune order book. **Depends on:** Stage 1 (perps data for funding) for the funding leg.
8. **Stage 8 — Paper trading.** Ledger, equity/drawdown, persisted risk state (F-02, F-06); engine-only degrade without Telegram (F-20).
9. **Stage 9 — Learning from losses.** Error analysis + model monitoring + loss attribution; consumes the prediction log that already exists.
10. **Stage 10 — Backtesting.** Real-data replay (Stage 1 recordings), regime-split reports, leakage/lookahead guards, fixed Sharpe (F-11). **Depends on:** Stage 1 recordings existing — start recording on day one of Stage 1 even before backtests are rewritten.
11. **Stage 11 — Prop-firm adapter.** Configurable risk-rules adapter on top of SURVIVOR. **Depends on:** Stage 6.
12. **Stage 12 — Telegram.** Full Part 14 command list; proxy-proof construction (F-01); audit-log rotation (F-18).
13. **Stage 13 — Hardening + docs.** Cwd-independent suite (F-16), pinned deps (F-19), install/launch docs, architecture docs; final green run from repo root.

### 6.6 Risks / open questions for the coordinator
- If the Stage 1 probe shows Bybit **and** OKX also blocked from Actions runners, the perps bot cannot run on the free runner fleet — the honest answer is a non-US VPS (or a different relay host), not another proxy workaround.
- The 90% win-rate objective (MISSION Part 1) is a research target, not a design parameter: no sizing or gate may be tuned to manufacture it (cf. deflated Sharpe, F-11).
- The v1 live bot on `main` must keep running untouched throughout; v2 merges only after the Stage 13 green run.

---

## 7. Stage 1 probe results — Bybit + OKX reachability from a runner (28 Nov 2026)

**Method:** `predator/probe_exchanges.py` (same method as `probe_binance.py`:
one endpoint at a time, serialized, 1 s spacing, read-only, no secrets).
Workflow: `.github/workflows/probe-exchanges.yml`.
**Run:** GitHub Actions run **46155771441**, headSha `dcef528`, 28 Nov 2026
~14:39 UTC, `ubuntu-latest`. Conclusion: **success**. Artifact
`probe-exchanges-results` holds the full JSON. Binance Vision re-probed
as a control (known good).

| Probe | Result | Detail |
|---|---|---|
| Bybit REST tickers (linear BTCUSDT) | **HTTP 403, 99 ms** | CloudFront: "configured to block access from your country" |
| Bybit REST orderbook | **HTTP 403, 26 ms** | same country block |
| Bybit REST funding history | **HTTP 403, 15 ms** | same country block |
| Bybit WS `stream.bybit.com/v5/public/linear` | **OK, 590 ms** | orderbook snapshot received (`seq 857208304635`) |
| OKX REST tickers BTC-USDT-SWAP | **HTTP 200, 227 ms** | `code 0` |
| OKX REST books | **HTTP 200, 183 ms** | asks ~59391.5 |
| OKX REST funding-rate | **HTTP 200, 144 ms** | `fundingRate 0.00005728...` |
| OKX WS `ws.okx.com:8443/ws/v5/public` | **OK, 575 ms** | trade received (`tradeId 3145851859`) |
| Binance Vision REST ticker (control) | **HTTP 200, 466 ms** | |
| Binance Vision WS aggTrade (control) | **OK, 1196 ms** | |

**Summary: 7/10 probes OK.** The 3 failures are all Bybit REST (geo-block).

**Verdict (decides the Part 6 design):**
- **OKX is the PRIMARY perps source — fully reachable (REST + WS).** Funding,
  OI, mark price, liquidations and klines all work from US runners.
- **Bybit is a WS-only SECONDARY source.** Trades, book, tickers (mark price
  + funding rate) and liquidations flow over WS; REST (funding history, OI,
  klines) is dead from US runners. The Bybit adapter treats REST as
  best-effort (soft fail) and serves mark/funding from the WS `tickers` topic.
- **NO non-US VPS is required for perps data.** The MISSION's "full perps
  bot needs a non-US VPS" branch does NOT trigger — OKX covers the full
  perps set from the free runner fleet.
- **Graceful degradation stands regardless:** Binance Vision spot is the
  anchor; the v2 layer starts and serves spot data even if both perps
  sources are down (Part 18).

**Caveats recorded:**
- Local (this VM) probe: Bybit REST also 403, OKX books/funding 200, but
  ALL WS handshakes timed out — including the known-good Binance Vision
  control — so this VM's egress blocks WS; runner results are authoritative.
- OKX `/tickers` (plural) returns the full SWAP list, not one instrument:
  the adapter uses singular `/ticker` / `/market/mark-price` for one symbol.
- The dispatch API (`gh workflow run` / REST dispatch) cannot trigger a
  workflow that exists only on a non-default branch (404); the probe
  workflow therefore also triggers on push to `predator-v2` (paths filter).

## Appendix — measured numbers (all runs done 28 Nov 2026 on this VM)

| Measurement | Value | How |
|---|---|---|
| Test suite (repo root, as specified) | 21 passed / 4 failed, 70.9 s | `python -m pytest predator/tests/ -q` |
| Test suite (`predator/`, clean proxy env) | **25 passed / 0 failed, 69.0 s** | `env -u …_PROXY … python -m pytest tests/ -q` |
| Secrets in repo | 0 matches | grep, see §2 |
| HMM fit, 2,000×3, 40 EM iters | **0.83 s** (blocks event loop) | `RegimeDetector.fit` timed |
| Regime warm-up | 2,000 × 5 s = **2.78 h** | constants in code |
| Skill gate, h=300 | ≥900 resolved → **2.5 h + 300 s** | `significance()` arithmetic |
| Drawdown across restart | 2.04% → **0.0%** (peak reset to initial) | replay on same DB |
| `from_dict` callers | **0** (saved HMM never loaded) | grep |
| Lines audited | 2,387 (incl. tests) | `wc -l` |

---

## 8. Stage 2 — Claude core integration + LPI v1 (28 Nov 2026)

### 8.1 The delivery and its independent verification

Zod's agent (Claude) delivered a fresh minimal core (LPI v0, online logit,
Arbiter v0, Survivor, paper execution, backtest, synthetic replay) as
`incoming/stage1-claude/`, committed as `2d5cfe0` ("unverified merge,
integration pending"). The directory is kept FROZEN as the delivery
snapshot; the integrated copy is `predator/core/`. The parent's
verification was re-run independently in a clean venv (NOT taken on trust)
and reproduced EXACTLY:

| Check | Result |
|---|---|
| Delivery tests | **7/7 pass, 0.05 s** |
| `run_paper.py` train (seed 1, 40k ticks) | 5 trades, win 0.20, net **−$22.29** |
| `run_paper.py` test frozen (seed 2) | 2614 trades, win 0.756, PF 2.95, net **+$9302.87** |
| `run_paper.py` control (signal=0) | 7 trades, win 0.14, net **−$32.16** |
| Secrets grep | clean (only `os.environ.get("TELEGRAM_BOT_TOKEN")`) |
| Network/subprocess/eval code | none; stdlib-only imports |

The test +$9302.87 is compounding at 3x leverage on a PLANTED edge in
synthetic data — plumbing proof only, nothing about real markets. The
control (near-zero trades on noise) is the most meaningful result.

### 8.2 Layout decision (the shadowing trap)

The delivery is a package named `predator/` while v1 has flat modules in
`predator/` (incl. flat `predator/config.py`) and no `__init__.py` at the
v1-tree root. Placing it at `predator/predator/` would make
`from predator.config import Config` resolve to the OLD flat v1 `config.py`
from the repo root but to the new package from inside `predator/` — the
same import string returning a different module depending on cwd. (From
the repo root, `predator/` is a namespace package; from inside it, the
`predator/` dir on `sys.path` makes `import predator` resolve to the
sub-package.) **Decision: the integrated core is `predator/core/`
(package `core`).** The delivery's internal relative imports work
unchanged under any package name; v1 flat modules are untouched; the
`incoming/` snapshot stays frozen as provenance. `run_paper.py` →
`predator/run_core_paper.py`; tests → `predator/tests/test_claude_core.py`
(v1 already owns `test_core.py`). Full suite after integration: **53
passed** (46 pre-existing + 7 ported).

### 8.3 What was fixed (measured, with the mechanism)

**Warm-up (the "5 trades" problem) — root cause measured.** The model
learns fast: first p≥0.55 at tick 61, p range 0.08–0.88 by tick 500. The
train run died because the Survivor daily-loss latch fired at tick 127
(equity $969.96 < 3% limit) and the v0 backtest never simulated a new day,
so the halt stayed latched for the remaining 39,873 ticks. Fixes:
warm-up gate (`LPI.warmed_up`, 500 matured labels; backtest observes
only until it opens), LR schedule 0.10 → 0.02 (tau 300),
`Survivor.new_day` clears daily-loss halts (max-drawdown stays latched),
backtest day rollover (`day_ticks=20000`), and a `Survivor.check`
reason-priority fix (max drawdown dominates and is never downgraded to
"daily loss" — v0 overwrote the reason, so a combined halt could be
cleared at the day boundary; found by the Stage 2 test). Result
(synthetic): train 5 trades/−$22.29 → **2656 trades/+$8838.92**, first
trade at ts 542 (gate); test frozen 2594 trades/+$9505.43; control 35
trades/−$64.84.

**Calibration (F-04) — fixed without repeating the v1 bug.** New
`core/calibration.py`: Platt scaling trained ONLY on raw outputs — the
pending queue stores `raw_p` at forecast time, buffer entries are
version-stamped, refit on the first 70% / accept only on held-out 30%
log-loss improvement. Two latent bugs found while porting: (a) the refit
trigger used `len(buf) % 100` — once the capped deque fills, refit runs
on EVERY label (ablation >120 s → ~26 s after fixing to a monotonic
counter; **v1's `Platt.add` has the same bug** — recorded here, not fixed
in v1 files); (b) frozen models kept training their calibrator on test
labels — frozen now means frozen everywhere (the first ablation run
scored the control as `None` because stale pending entries from the
previous stream never matured — the harness now clears pending per
phase; also recorded as a harness bug found by the debug run).

**Persistence (F-03) — proven by test.** `core/persistence.py` via the
Stage 1 state store (`core_lpi_<name>`, v1 JSON): logit, EWZ normalizers,
Platt incl. raw buffer, Hawkes/CUSUM state, `n_learned`, rolling
mids/flows windows. Save periodically + on shutdown; load on startup.
Round-trip test: train → save → fresh LPI → load → identical predictions
on the same continuation ticks (exact equality). The test caught a real
gap first (rolling windows were missing from the state) — fixed before
green. Pending queue + `resolved` deque are transient by design.

**EWZ scale-relative init (F-08 family).** `EWZ` used to start at v=1.0
absolute, which distorts early z-scores differently per notional scale
(measured: BTC-scale vs ETH-scale predictions differed by up to 1e-4
for the first ~100 ticks, because `v_a − 400·v_b` decays only as
(1−a)^n). The first observation now sets the mean/variance scale;
cross-scale predictions now agree to ~6e-12 (test bound 1e-9).

**Live-feed wiring.** `core/live_feed.py` converts Stage 1 typed events
to per-second core Ticks (perps book preferred, Vision spot fallback;
trades → USD-notional 1s buckets; Funding/OI/Liquidation/Kline counted
in `ignored_by_kind`, not silently dropped). `core/recorded.py` runs the
core over Stage 1 deterministic replay files, one LPI per symbol.
Causality tested (emitted ticks immutable). No real recorded data exists
yet — exercised on synthetic JSONL recordings.

### 8.4 Per-model evidence (SYNTHETIC — planted flow→price edge)

Protocol: `core/ablation.py` — train on seed 1 (40k ticks, learning on),
freeze, test on unseen seed 2 (40k ticks); OOS Brier skill vs the
empirical base rate on the last 5000 resolved labels of the test phase.
Keep rule decided BEFORE seeing numbers: keep only if OOS calibrated
skill beats base by > 0.01. Control: the frozen model on signal=0 data.

| Config | Hypothesis | OOS Brier skill (raw) | OOS Brier skill (cal) | Control skill (cal) | Decision |
|---|---|---|---|---|---|
| base (4 v0 feats) | flow/price/imbalance predict 30-tick direction | +0.0801 | **+0.1185** | −0.1556 | baseline (kept) |
| +hawkes | clustered aggressive buying (exponential-kernel buy/sell intensity ratio) precedes continuation | +0.0946 | **+0.1334** | −0.1348 | **KEEP** (+0.0149 > 0.01 bar), default ON |
| +cusum | abrupt flow-regime shifts (CUSUM on flow z) precede directional moves | +0.0829 | **+0.1238** | −0.1482 | **REJECT** (+0.0053 < bar); incremental over +hawkes +0.0088, also below bar; default OFF, code kept for a real-data re-test (Stage 10) |
| +both | — | +0.1065 | **+0.1422** | −0.1337 | hawkes kept, cusum rejected (see above) |

Notes: (1) calibration improves OOS skill in all 4 configs (+0.036…+0.041
over raw). (2) Control skill is strongly NEGATIVE — the correct signature
of no invented edge: a confident model loses to the base rate where there
is no signal; a positive control skill would have meant leakage.
(3) The Hawkes margin (+0.0149) is small — the keep is marginal and must
be re-confirmed on real data (Stage 10); if it does not confirm, drop it.
(4) One ablation run mislabeled base as base+hawkes (implicit LPI
defaults after the keep changed the default to `use_hawkes=True`) — the
configs now pass explicit flags; the corrected run reproduces the table
above exactly.

### 8.5 Rejected / deferred (not silently dropped)

- **CUSUM change-point feature — REJECTED** (evidence above). Code stays
  in `core/lpi.py` (`use_cusum=True` opt-in) for a real-data re-test.
- **HMM regime — DEFERRED to Stage 3.** The v1 `intelligence/
  regime_detection.py` is untouched; non-blocking refit + state-store
  persistence for it is Stage 3 work (Prediction engine owns the regime
  model). The 0.83 s blocking fit and the dead `from_dict` path are
  still open (F-03/F-15, unchanged).
- **Forced-flow priors (F-05) — DEFERRED to Stage 3.** The v1
  `ForcedFlowModel` is untouched; validation belongs to Stage 3 when the
  prediction engine is rewritten on the core.
- **Multi-horizon forecasts — DEFERRED to Stage 3.** The core has one
  horizon (30 ticks). Funding/OI/liquidation features are also Stage 3
  (the live feed counts them as ignored for now, visibly).
- **v1 `Platt` len-based refit trigger bug** — recorded here (§8.3a);
  v1 files were not modified in this stage.

### 8.6 Stage 2 test evidence

New tests: `predator/tests/test_claude_core.py` (7 ported verbatim from
the delivery, incl. the no-lookahead test) + `predator/tests/
test_lpi_stage2.py` (15 tests: Platt raw-only invariant, held-out
log-loss improvement, refit-trigger bound, pending-stores-raw,
warm-up gate (no trade before warm tick; gate-off trades cold),
Survivor day-reset semantics, persistence round-trip (exact),
backtest periodic save, ablation OOS on synthetic, live-feed
ticks/causality/determinism/ignored-kinds, per-symbol isolation +
scale invariance, recorded-replay determinism). **Full suite: 68 passed
from the repo root (252.82 s) and 68 passed from inside `predator/`
(317.45 s)** — audit venv, 28 Nov 2026. Breakdown: test_core 15 +
test_data_layer 21 + test_engine 10 + test_claude_core 7 +
test_lpi_stage2 15 = 68.

## 9. Stage 3 — Prediction engine (Part 7) (28 Nov 2026)

All numbers below are SYNTHETIC (no real recorded data exists yet — the
first recording run is Stage 8; every keep must be re-confirmed on real
data in Stage 10). Canonical protocol: `python -m core.ablation3
--n 20000` from inside `predator/` — train on seed 1, freeze, test on
seed 2, control on seed 3 with signal = 0 (planted edge OFF). Canonical
run 3 is the final measurement (run 1 was invalidated by the EWZ bug
below; run 2 measured the same broken perps config — the EWZ fix did
not change the +perps numbers, which is itself evidence the collapse
was collinearity, not the normalizer — see §9.4).

### 9.1 Multi-horizon evidence (SYNTHETIC, n=20000, train seed 1 / test seed 2)

Base heads (5 features: flow, ret, imb, flow-ret, hawkes):

| horizon | test n | base_rate | skill_raw | skill_cal | control skill_cal | monitor |
|---|---|---|---|---|---|---|
| very_short (30) | 5000 | 0.484 | +0.2652 | +0.2707 | -0.2223 | live |
| short (300) | 5000 | 0.462 | +0.0312 | +0.0267 | +0.0020 | live |
| intraday (900) | 5000 | 0.296 | -0.2139 | -0.2035 | -0.1547 | observe_only |
| multi_hour (3600) | 5000 | 0.574 | -0.0169 | -0.0462 | -3.5042 | live* |

\* multi_hour's monitor status is "live" (never demoted) but its
predictions are still observe-only: the trust gate requires n_eff ≥ 20
and its window holds only n=5000 labels at h=3600, so n_eff = 1.4.
Live-by-default was the bug; the gate is what makes it safe.

Control readings: very_short control -0.2223 and intraday -0.1547 are
the correct no-leakage signature (no signal → negative skill). The
multi_hour control -3.5042 is NOT a leak — the control window's label
base rate is 0.915 (measured directly: a trending window with almost no
down labels), so predicting ~0.5 against a 0.915 base rate gives Brier
~0.25 vs a base-rate baseline of ~0.078, i.e. skill ≈ -3.5
mechanically. The model invents no edge; it is punished for predicting
near 0.5 in a one-sided window. (short control +0.0020 is ~zero, as
expected.)

### 9.2 The Stage 2 online logit does NOT transfer to long horizons unchanged

Three separate failures, each measured, each fixed by configuration
(the standalone LPI keeps the Stage 2 defaults — §8.4 stands as
measured; the tuned values live only in `MultiHorizonLPI._head_kwargs`):

1. **Learning rate too hot.** At h=300, lr 0.02 → frozen OOS
   skill_raw -0.52, while batch logistic regression on the same
   (feature, label) pairs scores +0.032. At lr 0.001–0.002 the online
   logit matches batch (+0.030…+0.038). Mechanism: the per-label
   signal is ~3x weaker at h=300 (feature/label corr flow +0.164,
   hawkes +0.223, vs +0.428 / +0.482 at h=30), so the same step size
   overshoots. Fix: flat lr 0.002 for h ≥ 300.
2. **Learned intercept memorizes the train window's trend.** Frozen
   h=300 bias -2.36 (train base rate ~0.1) destroys OOS skill.
   Fix: `fit_intercept=False` for h ≥ 300. (h=30 actually improves
   with fit_intercept=False too — +0.18 → +0.26 raw — but the Stage 2
   defaults were kept for the standalone LPI; the MH very_short head
   uses the flat-LR retune instead, see §9.3.)
3. **Full Platt intercept is harmful at long horizons.** The label
   base rate drifts inside the 3000-label calibration window.
   Measured h=300: train-fitted Platt (a=0.44, b=0.53) vs test-refit
   (a=0.97, b=0.00); the stale intercept turned test skill_cal -0.08
   while skill_raw was +0.03. Fix: slope-only Platt
   (`platt_intercept=False`) for h ≥ 300, and the calibrator is fed
   ONLY after warm-up with its buffer cleared at the warm-up crossing
   (pre-warmup outputs come from the untrained model and poison the
   fit). Stage 2 h=30 numbers are unchanged by the gating (test
   skill_cal +0.2218 vs +0.2219 before).

**h=900 / h=3600 have no usable edge on this synthetic.** Batch LR:
h=900 train +0.011, test -0.029; the online h=900 weights stay ≈ 0
and test_raw -0.21 is driven purely by base-rate mismatch (predicting
~0.5 when the test window base rate is 0.296 gives skill ≈ -0.20
mechanically). Cause: the pressure process mean-reverts (~23-tick
half-life) while the label integrates 900+ ticks of noise. The heads
exist, are monitored, and stay observe-only — this is a property of
the synthetic generator, not proof that real long-horizon edges do
not exist. Stage 10 re-test on real data.

### 9.3 Very-short head retune (measured, not assumed)

The Stage 2 LR schedule (0.10 warm → 0.02) is too hot even at h=30.
Same frozen protocol, h=30, n=20000:

| config | test_raw | test_cal |
|---|---|---|
| Stage 2 schedule (lr 0.10→0.02, L2 1e-4) | +0.1783 | +0.2218 |
| flat lr 0.005, L2 0.01 | +0.2652 | +0.2707 |

The MH very_short head therefore uses flat lr 0.005, L2 0.01
(`_head_kwargs`). The improvement is from the LR/L2, not the
intercept (fit_intercept=False at the same LR/L2 gives +0.2675 —
indistinguishable). The standalone LPI keeps Stage 2 defaults.

### 9.4 Perps features — REJECTED (default OFF)

Four z-scored features (`core/perps.py`, OKX is the perps source):
funding_z, oi_chg (log OI change), liq_flow (signed liquidation
notional/s; long liq = forced selling, negative), divergence (OKX mark
vs spot mid in bps). Hypotheses stated in code. Canonical run 3,
calibrated OOS skill, base vs +perps:

| horizon | base skill_cal | +perps skill_cal | delta |
|---|---|---|---|
| very_short | +0.2707 | +0.2030 | -0.068 |
| short | +0.0267 | -0.1033 | -0.130 |
| intraday | -0.2035 | -0.1947 | +0.009 (both deeply negative) |
| multi_hour | -0.0462 | -0.0411 | +0.005 (both negative) |

Pre-set keep rule (same as Stage 2): keep only if OOS calibrated
skill beats base by > 0.01 on at least one horizon WITHOUT being worse
by > 0.01 on any other. The perps features fail it decisively — they
lose -0.068 and -0.130 where the base head has an edge. **Decision:
REJECT, default OFF (`use_perps=False`); code kept for a Stage 10
re-test on real data, exactly like Stage 2's CUSUM.**

The rejection is NOT "the features are noise" — that is the finding
worth recording. The features are genuinely predictive: every one
correlates |0.34|–|0.49| with the h=30 label (funding_z +0.496,
oi_chg +0.336, liq_flow +0.432, divergence -0.488 — comparable to or
stronger than the base features), and batch logistic regression on the
same pairs gains +0.07 (test skill +0.226 → +0.297). The failure is
the ONLINE learner: the four perps features are highly intercorrelated
(funding/divergence -0.93, funding/liq +0.81), and online SGD on 9
collinear features cannot reach the batch optimum in 20000 labels —
even retuned for collinearity (flat lr 0.005, L2 0.01) it plateaus at
+0.21 while the 5-feature base head reaches +0.27, and at h=300 it
stays at -0.103 with L2 0.01. Stage 10 open item: a collinearity-
capable online learner (weight averaging / decorrelation / periodic
batch refit) — or batch-refit heads — before perps features can ship.

Two bugs found by the ablation and fixed (both real, both in the
record because they changed numbers):
- **EWZ scale-relative init (v0 bug).** `EWZ` initialized its
  variance from the level's scale; when variation >> level (funding
  levels ~1e-4, varies by ~1e-3) it underestimated variance ~100x and
  early z-scores exploded to ±10–50, destroying the very_short head
  (+0.22 → -0.04 in canonical run 1). Fixed with prior variance
  scales (`EWZ(v0=...)`: funding 1e-6, OI 4e-8, liq 900, div 64) +
  clipping to [-5, 5]. Note the correction: the fix did NOT change
  the +perps canonical numbers (run 2 = run 1 to 4 decimals), which
  proves the collapse was collinearity, not the normalizer — the
  early-window explosion washes out over 20000 training labels.
- **Liquidation buckets not persisted.** Round-trip test caught it:
  0.478 vs 0.485 on the first continuation tick. Fixed by persisting
  buckets pruned to the last 3600 s.

### 9.5 Calibration monitoring (numbers)

`CalibrationMonitor` per head: rolling Brier vs base-rate baseline,
10 reliability buckets, paired t-stat with overlap-adjusted effective
n (n/horizon — the v1 gate arithmetic), skill tracked per regime.
Window scales with horizon (max(1000, 30×horizon) labels — judging a
1 h head needs ~30 independent labels = 108k ticks; the honest
timescale). Demotion at skill < -0.02 with n_eff ≥ 20; re-promotion
at skill > +0.02 (hysteresis — with +0.005 the head flapped
demote/re-promote every few hundred labels: skill swung -0.18 →
+0.16 between 100-label checks) AND a 500-label cooldown between
transitions. Every transition is logged + recorded in `events` (never
silent). Canonical run 3 logged 40 transitions across 8 head-phases
(4 heads × base/+perps × train+test). `trusted()` (skill > 0.005,
paired t ≥ 2, n_eff ≥ 20) is required for a prediction to be
tradeable — without it the multi_hour head was "live" with skill_cal
-0.047 in the first canonical run. `holm_trusted()` applies
Holm-Bonferroni across heads (audit F-10). Monitor verdicts are
cached (recomputed at most every 100 labels — the scan is O(window));
the cache is persisted, because a reloaded monitor recomputing
immediately while the saved one served its cached value made the
round-trip test fail on prediction STATUS (p_up matched exactly) —
fixed by persisting the trust cache.

### 9.6 HMM regime + forced-flow priors (deferred items closed)

**HMM — SHIPPED, v1 file untouched.** `RegimeEngine`
(`core/regime.py`) wraps the v1 `GaussianHMM`
(`intelligence/regime_detection.py`, UNTOUCHED on this branch).
Non-blocking refit: fits run in a single background thread on a
snapshot copy; `update()` only appends + polls `future.done()`.
Measured: worst update latency < 0.5 s during a 2000×3 / 40-iter
refit (v1 blocked 0.83 s). Scheduled refits every `refit_every` new
vectors (v1 froze forever after the first fit). Params + normalizer +
filter state (alpha — without it a reload diverges) persist via the
state store (`core_regime_<name>`, proven by round-trip test).
Fallback: fit/step failures fall back to a documented
volatility-transition detector (`VolTransitionDetector`, log-vol vs
its EWMA; QUIET z < -0.5, ACTIVE z < 1.0, else STRESSED) and the
fallback is recorded in `mode` (never silent). Regime feeds the
prediction engine as context: carried into each prediction's
supporting evidence + invalidating conditions, and the monitor tracks
skill per regime. Volatility is proxied by |1-tick log mid move|
(the v1 HMM used per-second traded volume, which the core Tick lacks)
— stated proxy, recorded here.

**Forced flow (F-05) — CLOSED, v1 hand-set priors REJECTED.**
SYNTHETIC, n=8000, test seed 2, three scenarios
(`core/forced_flow.py`: `synthetic_forced_stream`, cascade /
exhaustion / none):

| scenario | v1 ForcedFlowModel skill | conf | tradeable alone? | learned PerpsPrior OOS skill_cal |
|---|---|---|---|---|
| cascade | -0.1688 | 0.3 | No (gate 0.40) | +0.0106 |
| exhaustion | -0.2849 | 0.3 | No | +0.0069 |
| none | -0.3399 | 0.3 | No | -0.0001 |

The v1 model scores NEGATIVE Brier skill on EVERY scenario,
including the cascade scenario aligned with its own priors, and its
constant 0.3 confidence can never clear the 0.40 trade gate — it is
not shippable as a standalone trigger. Replaced by `PerpsPrior`: an
online logit on the same inputs (perps + flow context) plus two
interaction features encoding the mechanism (burst × selling /
burst × buying — a plain linear model cannot express an AND: batch
LR gained only +0.011 of a +0.056 Bayes edge without them), weights
learned from matured labels, flat lr 0.005 (lr 0.02 overshoots the
sparse signal). OOS skill_cal: cascade +0.0106 (clears the 0.01
bar), exhaustion +0.0069 (below the bar), none -0.0001 (no edge
invented). Shipped as a context signal, NOT a standalone trigger.
Note the calibration: the first version used a weaker edge
(0.70/0.45, threshold 2.5) whose Bayes skill was only +0.012 — too
weak to discriminate the models; the scenario was strengthened to
(0.85/0.40, threshold 2.0, Bayes +0.03…+0.06) so the test can
actually separate them.

### 9.7 Rejected / deferred (not silently dropped)

- **Perps features** — rejected (see §9.4); code kept, Stage 10
  re-test with a collinearity-capable learner + real data.
- **Intraday / multi-hour heads** — no edge on synthetic; exist,
  monitored, observe-only until real data says otherwise (Stage 10).
- **v1 `ForcedFlowModel` hand-set priors** — rejected as a standalone
  trigger (§9.6); replaced by the learned `PerpsPrior` context signal.
- **`run_core_paper.py` / `run_recorded`** still run the single-horizon
  LPI; wiring the multi-horizon engine + regime into the paper runtime
  is Stage 8 work (the engine is the library; the runtime integration
  is a later stage).
- **Monitor noise** — rolling skill on overlapping labels is noisy by
  construction; cooldown + hysteresis tame the flapping, but a longer
  window or a proper sequential test is Stage 10 work.

### 9.8 Stage 3 test evidence

New tests: `predator/tests/test_prediction_stage3.py` (19 tests:
per-horizon label maturity / no-lookahead, warm-up gate per horizon,
prediction object completeness, disagreement spread, per-horizon
calibration (raw-only, incl. the h=300 weak-signal case), monitor
demotion + re-promotion + effective-n gating + Holm, multi-horizon +
regime persistence round-trips (exact predictions — which caught two
real persistence gaps: liquidation buckets, trust cache), HMM
non-blocking refit (timing-asserted) + fallback, forced-flow decision
evidence, perps feed on canned events + perps OOS harness, EWZ v0,
perps-feature plumbing). **Full suite: 87 passed from the repo root
(283.78 s) and 87 passed from inside `predator/` (100.85 s)** —
`/tmp/pred-stage3-venv` (pytest 9.2.0, numpy 2.5.5), 28 Nov 2026.
Breakdown: test_core 15 + test_data_layer 21 + test_engine 10 +
test_claude_core 7 + test_lpi_stage2 15 + test_prediction_stage3 19
= 87. No Stage 2 regressions.

## 10. Stage 4 — Multi-agent architecture (Part 4) (28 Nov 2026)

Quantitative modules, NOT LLM conversations: specialized modules, async
computation, structured messages, clearly defined interfaces. Built on top
of the existing decision path (core LPI -> Arbiter v0 -> Survivor ->
execution) — no big-bang cutover. Package location decision: the agents
live in ``predator/core/agents/``, NOT a top-level ``predator/agents/``
(the §6.1 sketch said ``agents/``). Reason recorded in
``core/agents/__init__.py``: the agents wrap the core decision path and
share its imports, and a top-level package would repeat the Stage 2
shadowing trap (same import string resolving differently by cwd).

### 10.1 Framework

- ``core/agents/messages.py``: ``AgentMessage`` (frozen dataclass:
  sender, topic, payload dict, event-time ts, correlation id, message
  id) + the 17-topic vocabulary. Unknown topic / empty sender / non-dict
  payload / negative ts are refused at construction; a message in flight
  cannot be mutated (frozen) so a decision traces back to the exact
  payload that caused it. ``with_payload`` derives a message keeping the
  correlation id.
- ``core/agents/bus.py``: ``MessageBus`` — bounded asyncio queues per
  subscriber (default 1000). Backpressure is explicit: a publish to a
  full queue DROPS for that subscriber and counts it (``dropped``),
  never blocks the publisher. No shared mutable state between agents —
  the only cross-agent state is the bus and the persisted state store.
- ``core/agents/base.py``: ``Agent`` — ``topics``, async ``on_message`` /
  ``tick`` / ``start`` / ``stop``, per-call latency + error counters in
  ``health()``. ``handle()`` counts errors so one bad message never
  kills the agent.
- ``core/agents/orchestrator.py``: ``Orchestrator`` — ``step(tick)``
  feeds one tick to RADAR then pumps the bus to quiescence (bounded
  25 rounds). Delivery is concurrent (``asyncio.gather``) with a
  per-agent timeout (``agent.timeout_s``): a timeout is counted against
  that agent only and its message is dropped for it. Proven by test:
  a 2 s agent with a 0.1 s timeout adds < 1.5 s to the pump and the fast
  agent still receives its message.
- ``core/agents/system.py``: ``build_system()`` wires all 11 agents onto
  one bus (the single assembly point for tests and the Stage 8 runtime).

### 10.2 Agent inventory (11 — one line each in §10.3; interfaces here)

| Agent | Consumes | Emits | Wraps |
|---|---|---|---|
| RADAR | core Ticks / Stage 1 typed events | market.snapshot, market.feed_health | Stage 1 DataLayer types |
| FLOW | market.snapshot | flow.metrics (OFI, Hawkes ratio, acceleration) | core/lpi.py HawkesFlow + EWZ |
| LIQUIDITY | market.snapshot (book) | liquidity.state (depth, imbalance, spread, replenishment proxy) | typed BookUpdate |
| QUANT | market.snapshot | prediction.forecast (all horizons), quant.monitor, regime.state | core/horizons.py + monitoring.py + regime.py |
| MACRO | market.snapshot (clock) | macro.events | pluggable provider (NoOp / file JSONL) |
| MEMORY | market.snapshot | memory.recall (k-NN base rate) | own SQLite memory.db |
| PREDICTOR | prediction.forecast | prediction.consensus (one tradeable horizon) | core/horizons.py tradeable() gate |
| ARBITER | consensus, opportunity, liquidity, macro, memory | decision (BUY/SELL/WAIT/REJECT + reasons) | core/arbiter.py decide() |
| SURVIVOR | decision, account.equity, snapshot | order.approved / order.veto / risk.halt | core/survivor.py Survivor |
| EXECUTION | order.approved, snapshot | order.fill, account.equity | core/execution.py PaperAccount |

Deliberate split, QUANT vs PREDICTOR: QUANT OWNS the engine (the only
agent that steps ``MultiHorizonLPI``); PREDICTOR never steps a model —
it selects the tradeable horizon (``tradeable()`` gate re-checked on the
forecast payload) and emits one consensus. Two owners of one engine
would have been a bug; the split is documented in both modules.

HUNTER detection types shipped (full Part 5 taxonomy is Stage 5):
``liquidity_imbalance`` (|imb| >= 0.6 with depth) and
``aggressive_flow_acceleration`` (|Hawkes acceleration| >= 0.5).
``raw_score`` is a 0–1 detection strength, NOT a probability of success
(Part 5: high model score != high probability of success).

MACRO is honestly empty by default: ``NoOpMacroProvider`` reports
``available=False`` and zero events with the payload note "no macro
data"; ``FileMacroProvider`` reads an events JSONL file if present and
nothing else. No real calendar feed exists yet — that integration is
explicitly later work, and no macro event is ever invented.

MEMORY: SQLite ``state/predator/memory.db`` (own file, not a state-store
row — the state store holds versioned model state, MEMORY holds raw
historical rows). Feature vector [ret_1tick, imbalance, flow_norm];
outcome resolves only from later prices (horizon_ticks per row); recall
is k nearest neighbours with a resolved outcome, base rate = fraction
up, None when nothing is recalled (unknown, not 0.5). Retrieval is a
linear scan — fine at thousands of rows; an index is Stage 10 work past
~100k rows (documented in the module).

### 10.3 Veto proof (SURVIVOR absolute — audit F-02 closed on this path)

Three independent mechanisms, each proven by a test in
``test_agents_stage4.py`` (``test_survivor_veto_cannot_be_bypassed``,
``test_execution_rejects_forged_approval``):

1. **Structural**: EXECUTION subscribes ONLY to ``order.approved`` —
   never to ``decision``. A decision published straight at EXECUTION
   produces no fill (the test publishes one and asserts
   ``execution.fills == []``). There is no code path from a vetoed
   decision to a fill.
2. **Flag gate**: an ``order.approved`` is accepted only with
   ``survivor_approved: True``; a forged approval without the flag is
   ignored and counted (``rejected_forgeries``).
3. **Persistence (F-02)**: SURVIVOR risk state (equity, peak, day-start,
   halted, reason) saves to the Stage 1 state store as
   ``core_survivor_<name>`` v1 on every halt transition and on
   ``save()``, and restores at construction. Proven by
   ``test_risk_state_persistence_across_restart``: a daily-loss halt
   (equity 960 vs day-start 1000, peak 1020) survives a fresh agent on
   the same store with halt + reason + budgets intact, and the reloaded
   agent still vetoes. Day rollover is on EVENT time (tick ts // 86400)
   — the v0 wall-clock bug (F-06) is not repeated.

ARBITER decisions carry every reason (REJECT = hard blocker: STRESSED
regime / high-impact macro event / strongly contradicting memory base
rate; WAIT = no edge). A decision is data, not an order.

### 10.4 What is stubbed / deferred (not silently dropped)

- MACRO real calendar feed: provider interface shipped, NoOp + file
  providers only. A real feed (no API keys in this stage) is a later
  integration; ARBITER already consumes the topic.
- HUNTER full Part 5 taxonomy (absorption, liquidation cascades, OI,
  funding dislocations, spot/perp divergence, ...): Stage 5 work. The
  two shipped types prove the plumbing end to end.
- LIQUIDITY true cancellations: the book alone cannot separate an add
  from a cancel that never printed, so ``depth_delta_proxy`` is labeled
  a proxy. Per-order add/cancel events are Stage 5 work.
- MEMORY retrieval is a linear scan; index past ~100k rows is Stage 10.
- The paper runtime (``run_core_paper.py`` / ``run_recorded``) still
  runs the single-horizon LPI — wiring the agent system into the paper
  runtime is Stage 8 work (the agents are the library; ``build_system``
  + ``Orchestrator.run`` is the harness for it).

### 10.5 Stage 4 test evidence

New tests: ``predator/tests/test_agents_stage4.py`` (18 tests: message
schema, bus backpressure counting, interface conformance of all 11
agents, slow-agent timing assertion, SURVIVOR veto + forged-approval
rejection, risk-state persistence round-trip, MACRO no-op honesty +
file provider, MEMORY round-trip + base-rate 0.8 on synthetic data,
FLOW/LIQUIDITY metric values, both HUNTER detection types, QUANT
prediction-object completeness (all Part 7 fields) + PREDICTOR gating,
ARBITER BUY/WAIT/REJECT incl. STRESSED + FOMC, RADAR feed health +
typed BookUpdate, end-to-end 150-tick synthetic pipeline, injected
consensus -> BUY -> approved -> fill). **Full suite: 105 passed from
the repo root (99.38 s) AND 105 passed from inside ``predator/``
(100.63 s)** — ``/tmp/pred-stage3-venv`` (pytest 9.2.0), 28 Nov 2026.
Breakdown: 87 Stage 1–3 tests + 18 new Stage 4 tests. No regressions.

## 11. Stage 5 — Opportunity discovery + evaluation (Part 5) (28 Nov 2026)

All numbers below are SYNTHETIC (no real recorded data exists yet — the
first recording run is Stage 8; every keep must be re-confirmed on real
data in Stage 10). The detection evidence is measured on planted
scenarios, not claimed from the code.

### 11.1 Detection layer — the full Part 5 taxonomy (14 types)

``core/agents/detectors.py`` (``DetectorEngine``, pure — no bus, no I/O;
HUNTER is a thin wrapper). Every detector states its definition,
thresholds, inputs and missing-input behaviour in ``DETECTOR_SPECS``;
``DetectorEngine.status(symbol)`` reports per-type availability, so a
detector that cannot run is listed as unavailable with the reason,
never silently skipped. Detectors run only on typed Stage 1 events /
RADAR snapshots / FLOW + LIQUIDITY outputs via the bus.

Per-detector evidence (``/tmp/measure_stage5.py``, 20 randomized trials
per detector per arm: planted scenario vs noise/control scenario, quiet
deterministic baseline with per-trial jitter; the same scenarios are
the committed tests in ``test_opportunity_stage5.py``):

| detection type | planted-fire | noise FP | decision |
|---|---|---|---|
| liquidity_imbalance | 20/20 | 0/20 | KEEP |
| absorption | 20/20 | 0/20 | KEEP |
| aggressive_flow_acceleration | 20/20 | 0/20 | KEEP |
| liquidation_cascade | 20/20 | 0/20 | KEEP |
| unusual_oi_change | 20/20 | 0/20 | KEEP |
| funding_dislocation | 20/20 | 0/20 | KEEP |
| spot_perp_divergence | 20/20 | 0/20 | KEEP |
| cross_exchange_inefficiency | 20/20 | 0/20 | KEEP |
| volatility_transition | 20/20 | 0/20 | KEEP |
| order_book_anomaly | 20/20 | 0/20 | KEEP |
| statistical_deviation | 20/20 | 0/20 | KEEP |
| momentum_exhaustion | 20/20 | 0/20 | KEEP |
| short_term_dislocation | 20/20 | 0/20 | KEEP |
| emerging_regime_change | 20/20 | 0/20 | KEEP |

KEEP here means "the detector fires on its planted signature and stays
silent on the paired control, on synthetic data" — it is NOT evidence
of a real-market edge. No detector is claimed predictive of real
prices; that is Stage 10 work on real recordings. One real bug was
found by the measurement run and fixed: the divergence detector chose
its direction from the z-score even when the raw-bps leg was the one
that fired (a -25 bps divergence with z +0.5 was hinted UP); the
direction now follows the leg that fired.

Detectors marked UNAVAILABLE (by input, not by choice) — each is
reported by ``status()`` with the reason, and the system keeps running
without them (proven by ``test_missing_input_degradation_system_keeps_running``):

| detector | why unavailable until its input arrives |
|---|---|
| liquidation_cascade | No liquidation event ever seen. OKX is the only liquidation source (Stage 1 probe: Bybit has no liquidation WS topic for linear contracts). |
| unusual_oi_change | No OI observation ever seen. OKX only (Bybit OI has no public WS topic; its REST is 403'd from US runners). |
| funding_dislocation | No funding observation ever seen. OKX only. |
| spot_perp_divergence | No mark price ever seen. OKX only (spot leg from the Vision book). |
| cross_exchange_inefficiency | Fewer than 2 venues live with a book. One venue is a missing input, not an inefficiency. |
| emerging_regime_change | No regime state ever seen. |
| volatility_transition / statistical_deviation / short_term_dislocation | Not "ready" until 80 / 60 / 30 ticks of history exist (stated in status). |

RADAR now carries the perps summary (OKX funding/OI/liquidation/mark
z-scores + raw values + which kinds have been seen) and the per-venue
mid map in every snapshot payload, so HUNTER's perps and
cross-exchange detectors consume typed data, not a side channel
(``core/agents/radar.py``; proven by
``test_radar_carries_perps_and_venues_to_snapshots``: a snapshot after
OKX funding + OI + liquidation + mark and OKX/Bybit books carries
``available == {funding, oi, liq, mark}`` and both venues, with the
long-liquidation notional of that second at -1000 USD).

LIQUIDITY true cancel tracking (Stage 4 deferral) — CLOSED AS A
LIMITATION, not as a feature: the Stage 1 typed events carry L2 book
updates, NOT individual order add/cancel messages, and no public
OKX/Bybit WS topic exposes per-order add/cancel events for these
instruments. A true per-order cancel count is therefore NOT measurable
from the available data. The honest approximation is the
``depth_delta_proxy`` / ``cancel_proxy`` (net depth change minus traded
volume, labelled a proxy everywhere it appears — LIQUIDITY now emits
``cancel_proxy`` alongside ``depth_delta_proxy``), and
``order_book_anomaly`` uses it as one of three anomaly legs (spread /
top-share / cancel proxy). No number in the system pretends to be a
measured cancel count.

### 11.2 Evaluation layer — separate from detection

New 12th agent EVALUATOR (``core/agents/evaluator.py``) on the new
topic ``opportunity.evaluated``; the pure logic is
``core/agents/evaluation.py`` (``Evaluator`` / ``OutcomeStore`` /
``reliability`` / ``execution_cost_bps``). ARBITER consumes evaluated
candidates and re-decides when one lands on a tick it already has a
consensus for; the evaluation gate (calibrated p < 0.55, or expected
net return < 1 bp) downgrades a BUY/SELL to WAIT — it never creates a
trade the v0 edge did not already support, and with no evaluation the
v0 path is unchanged (Stage 4 arbiter tests pass unmodified).

Per-candidate fields (all measured, none assumed):

- **Directional probability**: the PREDICTOR consensus calibrated
  ``p_up`` (Stage 3), oriented to the candidate's hint — 0.9 for an UP
  candidate at p_up 0.9, 0.1 for a DOWN candidate at the same consensus.
  No tradeable consensus -> ``p_direction`` is ``None`` with the reason
  (never an invented 0.5). The raw detection score is explicitly NOT a
  probability (the strong-candidate test asserts p == 0.9 while the raw
  score is 0.8).
- **Expected return**: ``p*TP - (1-p)*SL - costs``; worked example in
  the test: p 0.9, TP 40, SL 25, cost 10.0 bps -> **+23.5 bps**;
  risk/reward TP/SL = **1.6**.
- **Execution costs**: round-trip taker fees (2 x 0.04% = 8 bps) + the
  walk-the-book slippage of the execution model (``walk_book``) for the
  evaluated size vs mid — verified against the model: 0.5 @ 100.01 vs
  mid 100.00 -> 1 bp one way, cost **10.0 bps**. The slippage leg
  subsumes crossing the spread, so the spread is NOT added on top; with
  no book the fallback is fees + spread, flagged "missing".
- **MAE / MFE / time-to-target / invalidation probability**: from
  MEASURED outcomes only (``OutcomeStore`` — resolved from later prices;
  MAE = worst adverse bps, MFE = best favorable bps, time-to-target in
  ticks, invalidation = stop level hit). Verified on known synthetic
  paths: +30 bps MFE / -20 bps MAE maturing at 30 ticks with no target
  hit; target hit at tick 12 resolves with ``time_to_target == 12``;
  stop hit resolves immediately with ``invalidated == True``. The
  summary quotes empirical means ONLY at >= 20 resolved outcomes
  (20-outcome synthetic store: MAE 10.0, MFE 20.0, invalidation 0.0);
  below that every excursion field is ``None`` with
  ``insufficient_history: True`` — the honest state of this system,
  which has no real recorded outcomes yet. Nothing is invented from an
  assumed distribution.
- **Model uncertainty**: disagreement across horizons (max-min p_up),
  the prediction's CI half-width, and the chosen head's monitor trust
  verdict.
- **Calibration**: the evaluator owns a Stage 3 Platt calibrator trained
  ONLY on raw consensus probabilities stored at candidate time with
  their matured labels (``record_outcome``; the agent feeds it from
  resolved ``OutcomeStore`` records). Calibration-curve check on
  synthetic scenarios with known base rates (stated p in {0.6, 0.7, 0.8,
  0.9}, 500 outcomes each at exactly those rates, seed 11, n = 2000):
  **max bucket deviation 0.013** (buckets [0.6, 0.8): stated 0.65 vs
  observed 0.639; [0.8, 1.0): stated 0.85 vs observed 0.863),
  **Brier skill vs a 0.5 baseline +0.312**. After feeding the same 2000
  outcomes, the Platt recalibrator is at version 8 (a = 1.131,
  b = -0.128) and maps 0.7 -> 0.6964 — i.e. it leaves an already
  calibrated input essentially alone, as it should.

### 11.3 End-to-end (SYNTHETIC)

Planted one-sided book (imbalance 0.8) at ts=70 with a tradeable
consensus p_up 0.9 for the same tick: RADAR -> HUNTER candidate
(``liquidity_imbalance``, UP) -> EVALUATOR (p_direction 0.9,
expected return > 0, ``insufficient_history`` honestly reported) ->
ARBITER BUY (reasons cite the evaluation) -> SURVIVOR approves ->
EXECUTION fill on the next tick's book. Noise run (flat, balanced,
p_up 0.52): no candidate, ARBITER WAIT, no fill. Veto run (same
planted edge, SURVIVOR latched on max drawdown): ARBITER BUY, veto
emitted, zero approvals, zero fills — SURVIVOR still cannot be
bypassed after the Stage 5 wiring.

### 11.4 Stage 5 test evidence

New ``predator/tests/test_opportunity_stage5.py`` (27 tests: all 14
detection types planted + noise, availability/missing-input
degradation, RADAR perps/venues payload, cancel-proxy labelling,
cost vs walk-book, evaluation arithmetic incl. the DOWN and
no-consensus cases, OutcomeStore MAE/MFE/time-to-target/invalidation,
20-outcome summary gating, calibration curve + Platt path, 3
end-to-end tests). One Stage 4 test was updated, not weakened: the
agent-conformance test now expects 12 agents (EVALUATOR joined).
**Full suite: 132 passed from the repo root (99.11 s) AND 132 passed
from inside ``predator/`` (99.83 s)** — ``/tmp/pred-stage3-venv``
(pytest 9.2.0), 28 Nov 2026. Breakdown: 105 Stage 1–4 + 27 new
Stage 5. No regressions.

## 12. Stage 6 — ARBITER + SURVIVOR, full Part 8 (28 Nov 2026)

All numbers below are SYNTHETIC (no real recorded data exists yet —
the first recording run is Stage 8; every keep must be re-confirmed
on real data in Stage 10). New pure modules: ``core/correlation.py``
(correlation matrix + correlated exposure), ``core/sizing.py``
(position sizing), ``core/agents/decision.py`` (the full decision
function); ``core/survivor.py`` extended (positions, exposure,
emergency halts, manual resume); ``core/agents/arbiter_agent.py`` and
``core/agents/survivor_agent.py`` rewired around them. No existing
test was weakened; two Stage 6 gates were corrected by the Stage 5
regression run itself (see §12.5).

### 12.1 ARBITER — the full decision function

``decide_full`` (``core/agents/decision.py``) returns a typed decision
(action + symbol + intended size + ordered reasons + the evaluation +
the prediction snapshot + feasibility + exposure + ``missing_inputs``)
from, in gate order: consensus presence -> hard blockers (STRESSED
regime, high-impact macro) -> regime UNKNOWN -> consensus not tradeable
-> candidate without evaluation -> no liquidity -> net edge (the
EVALUATOR expected return when present, else the v0 edge formula) ->
horizon disagreement / monitor trust / per-regime skill -> memory
contradiction -> exposure + intended size -> book feasibility ->
hunter agreement (informational). The v0 path is preserved for
consensus-only decisions (no candidate): BUY when the v0 edge clears,
with the unchecked items named in the reasons.

WAIT vs REJECT (load-bearing for the Stage 8 ledger): WAIT = conditions
may improve (no consensus, unevaluated candidate, untrusted head,
horizons disagree, edge below the minimum, book not yet seen); REJECT =
the opportunity is dead (STRESSED, macro, contradicting memory,
NEGATIVE net expectancy, unfillable, slippage over the limit, already
positioned, exposure cap reached). One deliberate split from Stage 5:
an evaluation expected return in [0, 1) bp still WAITs (may
re-qualify), but a NEGATIVE expected return REJECTs — Stage 5's gate
downgraded both to WAIT; the distinction is the task's decision matrix.

Decision matrix (pure ``decide_full``; every row is a committed test
in ``test_arbiter_survivor_stage6.py``):

| inputs | action |
|---|---|
| strong edge (p 0.9, exp +23.5 bps) + liquid book + trusted head | BUY, intended 6.0 |
| same, direction DOWN (p_up 0.1, DOWN hint) | SELL, intended 6.0 |
| evaluation expected return < 0 | REJECT (negative net expectancy) |
| 0 <= expected return < 1 bp | WAIT |
| no consensus at all | WAIT ("no consensus") |
| consensus not tradeable | WAIT |
| candidate with no evaluation | WAIT |
| evaluation p_direction < 0.55 / not evaluable / hint disagrees | WAIT |
| book fills < 50% of intended size | REJECT (unfillable) |
| book fills >= 50% but slippage > 15 bps | REJECT (slippage) |
| book fills 83% at 0.67 bps | BUY (partial fill is modeled) |
| regime STRESSED | REJECT |
| regime UNKNOWN | WAIT |
| horizon p_up spread >= 0.35 | WAIT |
| chosen head not trusted by monitor | WAIT |
| chosen head skill negative in current regime (n >= 20) | WAIT |
| high-impact macro event | REJECT |
| memory base rate strongly contradicts (>= 10 neighbours) | REJECT |
| already positioned in the symbol | REJECT |
| correlated book leaves partial budget | BUY, size reduced (6.6) |
| no liquidity state | WAIT |
| candidate with no book | WAIT |
| no book, no candidate (v0 path) | BUY, "feasibility unchecked" named |
| no evaluation, no candidate (v0 path) | BUY, v0 edge 24.5 bps |
| no equity / no position state | BUY, size/exposure deferred to SURVIVOR (named) |

NO SILENT DEFAULTS. Every missing input is named in ``reasons`` and
listed in ``missing_inputs``; a missing input REQUIRED for the path
being decided degrades to WAIT. Inputs not required for the path taken
(equity/positions/book on the consensus-only v0 path) are recorded as
"unchecked / deferred to SURVIVOR" — SURVIVOR still sizes, still
checks exposure, and still holds the absolute veto. The distinction is
documented in ``decision.py`` and is the deliberate reconciliation of
the Part 8 "no silent defaults" rule with the Stage 4 contract (which
the full suite still enforces).

### 12.2 Sizing formula (``core/sizing.py``, pure)

    risk_amount   = equity x risk_per_trade
    qty_risk      = risk_amount / stop_dist   (stop_dist in price units)
    qty_leverage  = equity x max_leverage / price
    qty           = min(qty_risk, qty_leverage)
    qty           = min(qty, symbol_budget / price)
    qty           = min(qty, total_budget / price)
    qty           = min(qty, corr_budget / price)

with symbol_budget = max_symbol_exposure x equity (0 if already
positioned — one position per symbol), total_budget =
max_total_exposure x equity - total existing notional, corr_budget =
max_correlated_exposure x equity - sum of max(0, rho) x existing
notional. Every binding cap is named in ``caps_applied`` in order.
Worked example (committed tests): equity 1000, price 100, SL 25 bps
(stop $0.25), risk 0.5% -> risk $5 -> qty_risk 20.0; leverage cap 30;
per-symbol cap 60% -> intended 6.0 (notional $600). Each cap binds in
isolation in its own test (leverage 200 -> 30; total 1400/1500 -> 1.0;
correlation ETH 400 @ 0.85 -> 6.6; ETH 1200 @ 0.85 -> blocked).

### 12.3 SURVIVOR — full enforcement set

``Survivor.check_order`` (``core/survivor.py``) is the single entry
point: halted? -> veto; daily-loss / max-drawdown check -> veto;
sizing with all caps (risk, leverage, per-symbol, total, correlation)
-> veto when blocked, else approve with qty <= the ARBITER's intended
size (the arbiter's size is a ceiling; SURVIVOR finalizes). Emergency
halt triggers, all latching: max drawdown, daily loss, feed outage
(``note_feed``: data_ok False AND staleness > 60 s), repeated errors
(``note_error``: 5 consecutive, ``note_ok`` resets), manual halt
(``halt`` / ``risk.control``). Un-halt path (audit F-07): MANUAL
RESUME ONLY (``manual_resume``) — never automatic — a typed, logged
event in ``halt_history`` that re-anchors the day-start (and, in the
agent, the peak) to the current equity; ``new_day`` still clears ONLY
a daily-loss halt. A drawdown halt survives a day boundary AND a
restart; a resume when not halted returns None (no phantom event).

Persistence is now v2 (``core_survivor_<name>``): equity, peak,
day-start, halted, reason, POSITIONS, error count, correlation matrix
+ source, halt/resume history (last 10). Saved on every halt/resume
transition, every fill, and on ``save()``. A v1 row loads with the base
fields and defaults for the new ones (proven by test); a corrupt row
starts fresh with a warning, never a crash. Proven: a daily-loss halt
+ an ETH position + 2 errors survive a fresh agent on the same store,
and the reloaded agent still vetoes.

### 12.4 Correlation — measured when possible, assumed otherwise

``core/correlation.py``: ``CorrelationMatrix.from_returns`` measures
Pearson correlations on aligned return series (a pair counts as
measured only with >= 30 overlapping observations; anything short
falls back to the default for that pair and is listed in
``unmeasured_pairs``). Until measured data exists, every distinct
BTC/ETH/SOL pair is assumed at **0.85 — ASSUMED, not measured**,
labelled as such everywhere (``measured=False``,
``source="assumed default ..."``), chosen at the conservative (high)
end of published 2023-2025 BTC/ETH correlation ranges (typically
0.8-0.9) so the cap binds early rather than late. No real recorded
data exists yet, so the default is the honest state of the system;
it must be replaced by measured values from recorded data (Stage 8/10).
Charged exposure = new notional + sum of max(0, rho) x existing
notional; NEGATIVE correlations are ignored (treated as 0) — a
correlation that inverts in stress must never offset risk. Verified:
perfectly correlated synthetic series measure rho > 0.99; a
2-observation series falls back to the 0.85 default.

### 12.5 Two real findings from the Stage 5 regression run

Both were caught by the existing Stage 5 end-to-end tests (which
failed 2/45 on the first Stage 6 run, then passed unmodified):

1. **Feasibility needs a fill fraction, not full fill.** The synthetic
   tick-70 book holds 5.0 ask depth vs the risk-sized intended 6.0;
   a full-fill rule REJECTed a trade the execution model would
   partially fill (5/6 = 83%). Rule adopted (``Config.min_fill_fraction
   = 0.5``): the book must absorb at least half the intended size at
   acceptable slippage; below that the size is unfillable -> REJECT.
   Partial fills are a modeled execution outcome (Stage 7).
2. **Same-tick re-decision vs its own position.** An evaluation landing
   after the first decision re-runs the decision for the same tick;
   the position that first decision opened must not block the
   re-decision as "already positioned". The agent now passes only
   positions opened on EARLIER ticks to the decision function (the
   pure function still REJECTs on any position in its input map).

### 12.6 Veto coverage (every approval path)

| path | proof |
|---|---|
| decision straight at EXECUTION | no fill (EXECUTION not subscribed to ``decision``) |
| forged ``order.approved`` without the flag | ignored, ``rejected_forgeries`` counted |
| ARBITER emitting an approval | impossible by construction (``order.approved`` not in its topics) |
| halted SURVIVOR (drawdown, daily loss, feed outage, repeated errors, manual halt — all five) | veto, zero approvals, zero fills |
| correlation-blocked decision | veto, zero approvals, zero fills |
| exposure-capped decision | approved at the capped qty only |
| approval after manual resume (typed ``risk.control``) | valid, flag True, fills |
| halt surviving a restart | reloaded agent still vetoes |
| halt surviving a day boundary (drawdown) | still halted next day |

### 12.7 Known limitations (not silently dropped)

- **Fill record carries the requested qty, not the filled qty**
  (``execution_agent.py``: the ``order.fill`` payload uses the pending
  qty while ``PaperAccount`` may have partially filled — e.g. 5.0 of
  6.0 on the thin tick-70 book). ARBITER and SURVIVOR therefore track
  a position notional slightly above the real one (conservative
  direction, but inaccurate). Stage 7 owns fill accuracy.
- **The ``order.approved`` flag is the trust anchor on the bus**: a
  forged approval WITH ``survivor_approved: True`` is
  indistinguishable from a real one at EXECUTION. The guarantee is
  structural (only SURVIVOR emits approvals; the topic is not in any
  other agent's topics) plus the flag gate — the same trust model as
  Stage 4, extended here to the new paths, not a new hole.
- **Correlation default is assumed (0.85)**, not measured — see §12.4.
- **Error counting is explicit** (``record_error`` / ``note_error``):
  the Stage 8 runtime must call it on feed/agent failures; the
  orchestrator does not yet wire agent error counters into SURVIVOR.
  Stage 8 work.
- **ARBITER's exposure view is advisory**: it sees positions only
  from fills on the bus; SURVIVOR enforces exposure authoritatively
  at approval. A position opened outside the bus (none exists in
  this system) would be invisible to ARBITER.

### 12.8 Stage 6 test evidence

New ``predator/tests/test_arbiter_survivor_stage6.py`` (62 tests:
decision matrix 28, sizing 8, correlation 4, pure SURVIVOR 10,
agent persistence 2, veto coverage 6, missing-input degradation 2,
end-to-end 2). **Full suite: 194 passed from the repo root (101.43 s)
AND 194 passed from inside ``predator/`` (100.39 s)** —
``/tmp/pred-stage3-venv`` (pytest 9.2.0), 28 Nov 2026. Breakdown: 132
Stage 1–5 + 62 new Stage 6. No regressions, no existing test touched.
Also 62/62 with hostile bracketed-IPv6 ``no_proxy`` set. All results
synthetic where market data is involved.

---

## 13. Stage 7 — Advanced execution engine, full Part 9 (28 Nov 2026)

All numbers below are SYNTHETIC (no real recorded data exists yet —
the first recording run is Stage 8; every keep must be re-confirmed
on real data in Stage 10). New pure module ``core/execution_engine.py``
(``Order`` / ``BookView`` / ``WorkingOrder`` / ``Fill`` /
``ExecutionEngine`` / ``FundingLedger`` / ``split_twap``); the agent
(``core/agents/execution_agent.py``) rewired around it;
``core/execution.py`` extended with ``open_filled`` /
``add_to_position`` (the backtest's ``open``/``close`` are untouched);
new bus topic ``market.funding``. No existing test was weakened; two
real bugs were found and fixed by the new tests themselves (see §13.6).

### 13.1 Execution model spec (parameters + approximations, stated)

| piece | model | parameters (``core/config.py``) |
|---|---|---|
| Market order | walks the contra side of the ARRIVAL book; never more than the depth offered; capped by ``max_participation`` (default 1.0 = no cap beyond the book) | ``taker_fee`` 0.0004 |
| Limit order, arrival | marketable (ask <= limit buy / bid >= limit sell) crosses as TAKER on arrival — the v1 semantics (``execution/paper_executor.py`` ``_try_fill``) | ``taker_fee`` 0.0004 |
| Limit order, resting | fills ONLY on a STRICT trade-through (ask < limit buy / bid > limit sell) as MAKER at the limit price; touch (ask == limit) never fills | ``maker_fee`` 0.0002 |
| Slippage | signed, vs the mid of the book AT EXECUTION TIME; reported split into walk component (``walk_slippage_bps``) and impact (``impact_bps``) | — |
| Queue priority | APPROXIMATION (honest): true per-order queue position is unmeasurable from public L2 data (Stage 5, cancels). ``queue_ahead`` = depth on our side at prices at-or-better than the limit when the order rests; each later tick's opposing aggressive volume (``sell_vol`` for a buy limit) consumes the queue ahead first; our order fills only after the queue ahead is exhausted AND the market trades strictly through. Labelled an approximation everywhere; ``queue_ahead`` is reported on every fill. | — |
| Partial fills / TIF | GTC rests until filled (no expiry in this stage); IOC fills what it can on the arrival tick, remainder cancelled; FOK fills everything on the arrival tick or nothing; a market order's remainder after the book is exhausted is cancelled, never invented | — |
| Market impact | Linear temporary impact, ``impact_bps = impact_kappa_bps * participation`` with ``participation = filled / total depth offered on the contra side``. Charged to SUBSEQUENT fills in the same parent order's window (first fill pays the walk price only); passive fills add no impact; resets when the parent completes. | ``impact_kappa_bps`` 10.0 (a modelling choice, NOT a measured market constant) |
| Latency | order decided at tick ``t`` arrives at ``t + latency_ticks``; the engine raises on a pre-arrival book and the agent gates on it | ``latency_ticks`` 1 |
| Funding (perps) | ``FundingLedger.accrue`` charges open positions per interval from the OKX funding rate WHEN SUPPLIED (``market.funding`` topic / ``apply_funding``). A ``None`` rate records ``status: "unavailable"`` and charges 0 — a funding rate is NEVER invented. Payment (positive = we pay) = ``side * qty * price * rate``. | ``funding_interval_s`` 28800 (8 h) |
| TWAP splitter | ``split_twap``: N equal child qtys (last takes the rounding remainder, slices sum exactly); one child market order per tick, each capped by ``twap_participation``; unfilled child qty rolls to the next child; the last child's cap-bound remainder is left unfilled, never chased | ``twap_participation`` 0.10 |

Fill-record contract (the Stage 6 §12.7 bug, fixed): every fill
carries ``qty`` == ``filled_qty`` (what actually filled) and
``requested_qty`` separately, plus ``remaining_qty``, ``avg_price``,
``fee`` / ``fee_rate`` / ``liquidity`` (taker/maker/none),
``slippage_bps`` / ``walk_slippage_bps`` / ``impact_bps``,
``participation``, ``queue_ahead`` and ``status`` (FILLED /
PARTIALLY_FILLED / WORKING / CANCELLED / REJECTED). Zero-fill state
records (WORKING / CANCELLED with no fill) carry ``kind: "order"`` so
consumers filtering ``kind == "open"`` never count them as fills.
``order.fill`` for a close carries the EXIT price from the ledger (the
old agent code reported the entry price — fixed here too).

Two paper-book assumptions, stated so Stage 10 can challenge them:
(1) the book is treated as replenishing between ticks — each TWAP
child / later tick sees a fresh snapshot, so the model does NOT
deplete the book across ticks (a paper trade cannot move the recorded
book); the TWAP saving below is measured under that assumption and
would be smaller on a real book. (2) Stops/targets are set from the
FIRST fill's entry and never move when later children average the
entry in (documented in the agent).

### 13.2 The fill-record bug fix (7a) — evidence

Reproduction (``test_fill_record_bug_regression_partial_fill_notional``):
approved BUY 6.0 at ts 70, execution tick 71 with 5.0 total ask depth.
Before the fix the ``order.fill`` payload carried ``qty: 6.0`` while
``PaperAccount`` held 5.0. After the fix the record is ``qty: 5.0``,
``requested_qty: 6.0``, ``remaining_qty: 1.0``,
``status: PARTIALLY_FILLED``, ``avg_price: 100.025`` (walk of 1.0 each
at 100.005 / .015 / .025 / .035 / .045), and SURVIVOR's tracked
notional is ``5.0 x 100.025 = 500.125`` — strictly below the requested
600. The same assertion holds end to end (§13.5). Two supporting
fixes ride with it: ``Survivor.on_fill`` now ACCUMULATES repeated
open fills for one symbol/side (TWAP children, limit remainders) at
the weighted-average entry instead of overwriting, and
``ArbiterAgent`` accumulates the notional the same way — overwriting
would have understated exposure after the first child.

### 13.3 TWAP vs immediate (SYNTHETIC, measured)

Ladder book (mid 100.00): asks 1.0 @ 100.005, 1.0 @ 100.05,
1.0 @ 100.20, 1.0 @ 100.50, 20.0 @ 101.00 (24.0 offered). Order 6.0.

| execution | avg price | slippage vs mid |
|---|---|---|
| immediate market 6.0 | **100.459167** | **45.92 bps** |
| TWAP 4 x 1.5 (10% cap) | **100.029377** | **2.94 bps** |

The TWAP saving is ~43 bps on this ladder — it comes from not walking
the expensive deep levels at once. Each child filled exactly 1.5 at
participation 0.0625 (<= 0.10 cap), and the impact accumulated
monotonically inside the window (child avgs 100.020000 / 100.026251 /
100.032503 / 100.038754 — each later child pays more than the first).
The comparison is reproduced at the agent level (same numbers through
the bus, 4 ticks) and at the engine level. Caveat, stated in the test
and in §13.1: the book replenishes between ticks in this model.

### 13.4 Market impact — measured monotonicity (SYNTHETIC)

Same book (25.0 offered), kappa 10 bps, one window: a first fill of
12.5 (participation 0.50) pays impact 0.0 and leaves 5.0 bps behind;
an identical second fill pays ``impact_bps == 5.0`` and a worse avg
price. A first fill of 25.0 (participation 1.00) leaves 10.0 bps.
With kappa 0 the impact is 0. Slippage decomposes exactly:
``slippage_bps == walk_slippage_bps + impact_bps`` (asserted to 0.01).

### 13.5 End-to-end veto + partial fill (SYNTHETIC)

Full 8-agent orch, planted edge (as Stage 6): ARBITER BUY, SURVIVOR
approves 6.0, execution tick 71 made thin (5.0 ask depth) → open fill
``qty 5.0 / requested 6.0 / PARTIALLY_FILLED / avg 100.025``;
SURVIVOR notional 500.125 AND ARBITER notional 500.125 (both match the
filled notional, not the requested 600). Forged limit and forged TWAP
approvals (``survivor_approved: False``) are both rejected and counted
(``rejected_forgeries == 2``), zero fills — the veto gate is the same
single ``order.approved`` entry point for every new order type/path.

### 13.6 Two real bugs found by the new tests (both fixed, no test weakened)

1. **Zero-fill state records counted as open fills.** The WORKING
   record emitted when a GTC limit rests carried ``kind: "open"`` with
   ``qty: 0.0``, so a consumer filtering open fills saw a phantom
   second fill (GTC test showed ``[2.0, 0.0, 4.0]``). Fixed: state
   records carry ``kind: "order"`` (engine ``empty_fill``); real fills
   keep ``kind: "open"``.
2. **IOC double-emit.** The first version of the agent emitted the
   partial IOC fill as PARTIALLY_FILLED and then re-emitted it as
   CANCELLED — SURVIVOR would have counted the qty twice. Fixed: the
   final status is decided BEFORE the single emit (one fill event, one
   bus message).

### 13.7 Known limitations (not silently dropped)

- **GTC orders have no expiry in this stage** (v1 had a 30 s TTL).
  A working order that never trades stays WORKING; expiry / cancel
  wiring is a Stage 8 runtime concern.
- **TWAP children are always market orders.** A limit parent with
  ``execution: twap`` is accepted as a plain limit order (TWAP ignored,
  documented in the agent); a passive TWAP is not modeled.
- **The book replenishes between ticks** (§13.1) — TWAP savings are
  measured under that assumption.
- **Queue position is an approximation** (§13.1) — no public feed
  exposes per-order queue data; the honest upgrade would be a venue
  feed with individual order events, which does not exist for these
  instruments.
- **Impact kappa (10 bps) is a modelling choice**, not a measured
  market constant; it must be calibrated on real fills (Stage 10).
- **Funding accrues only when a ``market.funding`` message arrives**
  (Stage 8 runtime wires it from OKX Funding events); no funding
  timer exists in the agent yet.
- **The ``order.approved`` flag remains the trust anchor** (Stage 6
  §12.7): a forged approval WITH the flag is indistinguishable from a
  real one. Same structural guarantee, extended to the new paths.

### 13.8 Stage 7 test evidence

New ``predator/tests/test_execution_stage7.py`` (29 tests: config 1,
market fills 4, limit orders 4, impact 3, no-lookahead 1, funding 2,
TWAP 2, agent fill-bug/latency/lookahead 3, agent limit/TIF 4, agent
TWAP 2, agent funding 1, close-fill price 1, veto 1, end to end 1).
**Full suite: 223 passed from the repo root (100.35 s) AND 223 passed
from inside ``predator/`` (99.44 s)** — ``/tmp/pred-stage3-venv``
(pytest 9.2.0), 28 Nov 2026. Breakdown: 194 Stage 1–6 + 29 new
Stage 7. No regressions, no existing test touched. Also 29/29 with
hostile bracketed-IPv6 ``no_proxy`` set. All results synthetic where
market data is involved.

---

## 14. Stage 8 — paper trading runtime (Part 10) — 28 Nov 2026

### 14.1 Runtime architecture

One entry point, `predator/run_paper_v2.py`, PAPER only (refuses LIVE
exactly like the existing guards: `TRADING_MODE=PAPER`,
`LIVE_TRADING_ENABLED=false`, `INITIAL_CAPITAL=1000`, enforced in
`config_from_env()` and in `Config` itself). Three modes, one code path
for the decision system in all of them:

- **synthetic** — deterministic `synthetic(seed, n)` ticks, for tests
  and demos. `--ticks N` is the number of ticks to RUN; `--skip K`
  continues a relay at tick K (`--ticks 44 --skip 86` steps 86..129).
- **recorded** — Stage 1 deterministic replay of JSONL recordings
  (`--recording file.jsonl`, repeatable); same event order/timestamps
  as recorded.
- **live** — the Stage 1 `DataLayer` (OKX perps primary, Bybit WS
  secondary, Vision spot anchor; graceful degradation, starts safely
  with any subset of feeds including zero) feeding typed events through
  `live_feed.py` into the agent system. Operator-only: no live network
  in unit tests (tested with canned adapters only).

The runtime (`predator/core/paper_runtime.py`, `PaperRuntime`) builds
the full system via `build_system` + `Orchestrator.run` and runs the
complete decision path on every tick: RADAR → FLOW/LIQUIDITY →
QUANT/PREDICTOR (multi-horizon + regime) → HUNTER → EVALUATOR →
ARBITER → SURVIVOR → EXECUTION, simulating the full paper lifecycle:
entries, exits, fees, slippage, funding, partial fills, position
management, realized/unrealized P&L, equity, drawdown, complete trade
ledger. Single symbol for now (default BTCUSDT, configurable);
`build_system` builds one QuantAgent per symbol, so multi-symbol is a
later extension, not a redesign.

Event routing (same code path live == recorded): typed events go to
`LiveFeed` for Ticks; Funding/OI/Liquidation/MarkPrice/Kline go to
`RadarAgent.note_event()` (perps + venue-mid + feed-health bookkeeping,
NO snapshot emission — avoids double-stepping downstream agents, since
`ingest_event` on BookUpdate also emits a snapshot). Funding events
additionally publish `market.funding` on the bus. Unknown event kinds
are counted and logged, never fabricated.

### 14.2 Relay persistence (the core requirement)

Everything decision-relevant persists under `state/predator/`
(`state.db` versioned SQLite + `memory.db` + `raw/` recordings;
`state.db*`/`memory.db*` and `raw/` are gitignored — runtime state is
never committed). State names are `core_<agent>_paper`
(`core_survivor_paper`, `core_execution_paper`, `core_mh_paper`,
`core_regime_paper`, `core_quant_paper`, `core_radar_paper`,
`core_hunter_paper`, `core_flow_paper`, `core_liquidity_paper`,
`core_memory_paper`, `core_arbiter_paper`, `core_evaluator_paper`).
Persisted per agent: SURVIVOR (equity/peak/day_start/day/halt/reason/
error count/budgets — see §14.6 bug 3 for the day field), EXECUTION
(account, working order incl. full Order + WorkingOrder state,
funding ledger + payments log, fills, impact window, order sequence),
QUANT (multi-horizon engine + regime + `_prev_mid` + `last_regime`),
EVALUATOR (OutcomeStore + Platt + calibration pairs), MEMORY
(`_prev_mid`; pattern rows already durable in SQLite), HUNTER
(DetectorEngine deques + cooldown clocks), FLOW (EWZ/Hawkes/deques/
prev_ratio), LIQUIDITY (`_prev`), RADAR (feeds, venue mids, PerpsFeed
state), ARBITER (`_positions` + `_positions_known`). PREDICTOR/MACRO
are per-tick/stateless and need no persistence. ARBITER
`_evaluations`/`_opportunities` and HUNTER `candidates` are
same-tick-only, transient by design. The relay boundary is between
ticks (bus drained). Order ids never repeat across a relay: the
execution order sequence moved from a module-global counter to a
per-agent counter persisted as `next_order_seq`.

Two persistence gaps were found by the relay tests and fixed in this
stage (both in `core/lpi.py`, LPI `state_dict`/`from_state`):
- **`resolved` was not saved.** The matured-label history that
  `brier_skill()` (and hence the reported skill table) reads was
  dropped at every stop, so a relayed run's skill table restarted at
  n=0 while the uninterrupted arm showed n=90.
- **`pending` was not saved.** Stage 3 had called the in-flight
  forecast queue "transient by design"; the relay test measured the
  cost exactly: very_short n=60 vs 90 — the 30-label gap is precisely
  the horizon (30 ticks) of labels in flight at the boundary. Stage 8's
  relay-exactness supersedes the Stage 3 design note; both deques are
  bounded (pending ≤ horizon entries per head, resolved ≤ 5000), so the
  payload stays small and is written only at periodic saves + stop.

### 14.3 Relay proof (measured)

`predator/tests/test_paper_runtime_stage8.py`, relay tests on
hand-built ticks (injected BUY consensus at ts 70, planted imbalance,
thin tick-71 book → partial fill 5.0/6.0 @ 100.025; time exit at
tick 101):

- **Position relay** (run A 0..85, run B 86..129 vs uninterrupted
  0..129): equity, cash, peak, drawdown, fees, funding, n_trades,
  n_fills, memory_rows, ledger, fills, position and skill_table all
  EQUAL; MH engine `state_dict()`, regime `state_dict()` and HUNTER
  engine `state_dict()` EQUAL by direct comparison. Tick counts:
  86 + 44 = 130. The trade closed by time exit at tick 101 in both
  arms. Run B's fresh runtime loaded the open position (5.0 @ 100.025)
  before stepping a tick.
- **Working-order relay** (GTC limit buy 6.0 @ 99.9, rests at 80,
  fills as maker at tick 90): same full equality; order id identical
  across the relay; fill 6.0 @ 99.9, maker fee 0.0002.
- **Halt + budgets relay** (5 errors → halt "repeated errors" before
  stop; run B loads halt, error_count 5, same equity/peak/day_start;
  no approvals while halted even with a fresh BUY consensus; manual
  resume works after the relay).
- **CLI relay** (synthetic, `--ticks 86` then `--ticks 44 --skip 86`
  vs `--ticks 130` uninterrupted, separate state dirs): 86 + 44 = 130
  ticks, memory_rows 130 = 130, skill_table identical, equity 1000.0 =
  1000.0, halted False in both.

### 14.4 GTC expiry

`Config.gtc_ttl_s = 30.0` (v1 TTL), validated `> 0`. Event time comes
from the decision tick; the expiry check runs BEFORE execution on each
snapshot and applies to resting GTC limit orders only. An expired order
emits a CANCELLED empty fill (kind `"order"`, note with the expiry) and
can never fill afterwards. Tested: order decided ts 70, TTL 30 —
cancelled at tick 101 (101−70=31 > 30), trade-through at 102 fills
nothing; control arm with trade-through at tick 85 fills 6.0 as maker.

### 14.5 Wiring closed from earlier stages

- **Funding**: RADAR perps Funding events → `market.funding` →
  `FundingLedger.accrue`. Charged in the runtime when the rate is
  available (measured: rate 0.0001 on 5.0 @ 100.025 → payment
  0.0500125, reported 0.050012 after the report's 6-decimal rounding);
  `None` rate records `status: "unavailable"` and charges 0
  (`funding_unavailable == 1`). No funding timer exists (Stage 7
  note stands): funding accrues exactly when a Funding event arrives,
  and the report honestly says "no funding rate seen — charged 0,
  never invented" when none ever arrived.
- **data_ok gating**: QuantAgent subscribes to `market.feed_health`;
  `data_ok=False` for its symbol forces ALL heads observe-only via
  `CalibrationMonitor.force_observe_only()` (the same `status` field
  the skill demotion uses, so `tradeable()` sees it with no second
  gate); auto re-promotion is suspended while forced and the demotion
  is cleared explicitly on recovery. A forced demotion reloads as
  forced (a restart must not silently re-promote a head whose feed is
  still down). SURVIVOR's feed-outage halt (down AND stale > 60 s)
  remains the second line. Per-adapter → head mapping is future work
  (perps heads are OFF by default; `use_perps=False`).
- **Error counting**: the runtime polls orchestrator-counted agent
  errors after every tick (`_poll_agent_errors`) into
  `SurvivorAgent.record_error` (5 consecutive → emergency halt), and
  in live mode counts adapter available→down transitions via DataLayer
  health polling. Tested: 4 errors → no halt, 5th → halted ("repeated
  errors"), halt survives a relay, manual resume works, `record_ok()`
  resets the counter.
- **Live recorder**: in live mode the DataLayer writes raw events to
  the Stage 1 raw store (`state/predator/raw/`, rotation already
  exists). Tested with canned adapters: 20+ events recorded as JSONL,
  first event BTCUSDT. Real-data accumulation starts with the first
  live runtime run — Stage 10's input. No live run against real
  exchanges was made in this stage.

### 14.6 Bugs found and fixed during Stage 8

1. **MEMORY fsync-per-tick (performance)**. First CLI smoke run
   (`--mode synthetic --ticks 1500` on the real state dir) took >281 s
   wall (21 s CPU) and was killed — mostly idle/sleeping, state.db-wal
   growing. Root cause: `MemoryStore` committed with a full fsync per
   tick (rollback-journal mode). Fix: WAL + `synchronous=NORMAL` in
   `MemoryStore.__init__`. Same run after the fix: **16.6 s for 1500
   ticks** (~11 ms/tick, ~45× faster than real time; a 6 h live run at
   21600 ticks is ~4 min CPU). Tradeoff documented in code: a clean
   shutdown checkpoints; only an OS crash could lose the last
   checkpoint window, pattern rows rebuild, and the relay model is
   stop-based.
2. **Report after stop (crash)**. `run()` built the report AFTER
   `stop()` closed the MEMORY sqlite → `ProgrammingError: Cannot
   operate on a closed database`. Fixed: `run()` builds the report
   BEFORE `stop()`; `_memory_rows()` is None-safe.
3. **SURVIVOR day-boundary relay bug (real)**. `SurvivorAgent`
   `state_dict` did not persist `_day`: a relay crossing a day
   boundary silently swallowed the rollover and a daily-loss halt
   stayed latched. Fixed: `"day"` persisted and restored.
4. **Synthetic `--skip` stepped 0 ticks (CLI)**. `--ticks 44 --skip 86`
   generated only 44 ticks and skipped all of them. Fixed:
   `_run_synthetic` generates skip+n ticks, so `--ticks` means ticks
   to RUN after the skip. Regression test added.
5. **LPI `resolved`/`pending` not persisted** — see §14.2.

### 14.7 The trust gate on the synthetic edge (measured — read before Stage 9)

The real QUANT path essentially never trades on the synthetic edge
within reasonable test time. Standalone `MultiHorizonLPI`, synthetic
seed 1, warmup 100, 20000 ticks: very_short monitor skill swings
−0.10…+0.31 and `trusted()` flaps (demoted once at skill −0.2245,
re-promoted at +0.1492; trusted True ONLY at the tick-18000 checkpoint,
t=2.17; False again at 20000, t=0.48, skill +0.114). Root cause: the
rolling window is capped at 1000 labels → n_eff ≤ 33.3 bounds the
t-stat. Consequence: lifecycle/relay tests use the Stage 6/7
injected-consensus pattern (publish a tradeable consensus on the bus
before the planted tick), NOT the real QUANT path — they test the
lifecycle (entries/exits/fees/funding/partial fills/ledger/equity
math), not QUANT trust. Two full-system gates the Stage 7 e2e never
met had to be stood in by the harness, and both are honest test
design, documented in the test file: (a) the real QUANT monitor
reports the head UNTRUSTED on this edge, so the harness injects a
trusted-monitor state (skill 0.15, n=500, live); (b) real MEMORY on
flat ticks resolves every outcome to 0.0, so its recall (base_rate 0.0)
correctly REJECTs a BUY at the ARBITER's memory-contradiction gate —
the harness injects a non-contradicting recall (base_rate 0.6, 20
neighbours). Both injections also set the ARBITER attribute directly,
because `pump()` delivers one round's messages concurrently in
ARBITER's topic order (CONSENSUS before MONITOR/MEMORY), so a
same-round bus publication would land AFTER the decision it was meant
to inform. The trust-gate re-tune on real data is Stage 9/10 work; the
gate itself is NOT weakened for tests. The trust-timescale test
(~13 s) pins this behavior: very_short `brier_skill > 0` at end and
`trusted()` True at least once over 20000 ticks, but NOT at tick 20000.

### 14.8 Launch commands

From `predator/` (or the repo root with `predator/` prefixed paths;
see `predator/README.md`):

```
# Synthetic (tests / demos) — 1500 ticks, state in state/predator/
python run_paper_v2.py --mode synthetic --ticks 1500
# Relay continuation: first 86 ticks, then 44 more on the same state dir
python run_paper_v2.py --mode synthetic --ticks 86 --state-dir state/predator/
python run_paper_v2.py --mode synthetic --ticks 44 --skip 86 --state-dir state/predator/
# Recorded replay (deterministic; same recording => same ledger, twice)
python run_paper_v2.py --mode recorded --recording rec.jsonl
# Live feed (OPERATOR ONLY — real adapters, records raw events to state/predator/raw/)
python run_paper_v2.py --mode live
```

Recorded-replay determinism (CLI, verified 28 Nov 2026): two runs of
the same 130 s recording (261 events, 1 Funding @ 0.0001) on fresh
state dirs — ALL compared keys equal (ticks 130, events 261,
funding_events 1, last_funding_rate 0.0001, memory_rows 130).
Synthetic CLI: 300 ticks in 1.4 s, trades=0, equity=1000.0. All
results synthetic where market data is involved.

### 14.9 What is still synthetic / not done

- No real recorded data exists yet; every market-data result in this
  stage is SYNTHETIC. The live recorder is wired but no live run
  against real exchanges was made in this stage.
- No funding timer (funding only on Funding events); per-adapter →
  head `data_ok` mapping; multi-symbol runtime; MEMORY linear-scan
  index past ~100k rows (Stage 10: per-tick cost grows with row count
  — ~4.7 ms/tick at 300 rows, ~11 ms/tick at 1500 rows).
- ARBITER cannot yet request limit/TWAP execution: `decide_full`
  emits no `order_type`, ExecutionAgent defaults to market, so
  limit/TWAP orders only enter via direct `order.approved` (Stage 7
  pattern). Correlation default still assumed 0.85, not measured.
- Impact kappa (10 bps) still uncalibrated; queue position still an
  approximation (§13.1).

### 14.10 Stage 8 test evidence

New `predator/tests/test_paper_runtime_stage8.py` (17 tests: PAPER
guard 2, full lifecycle 1, funding 1, synthetic clean run 1,
synthetic skip 1, relay position 1, relay working order 1, relay
halt/budgets 1, GTC expiry 2, data_ok gate 1, error-count halt 1,
agent-errors feed counter 1, recorded determinism 1, live recorder
with canned adapters 1, trust-timescale measurement 1).
**Full suite: 240 passed from the repo root (137.91 s) AND 240 passed
from inside `predator/` (139.76 s)** — `/tmp/pred-stage3-venv`
(pytest 9.2.0), 28 Nov 2026. Breakdown: 223 Stage 1–7 + 17 new
Stage 8. No regressions, no existing test touched. All results
synthetic where market data is involved.

---

## 15. Stage 9 — Learning from losses (Part 11) (28 Nov 2026)

All numbers below are SYNTHETIC (constructed scenarios + hand-built
ticks + the deterministic generator; no real recorded data exists
yet). The framework is built on synthetic + recorded data by design;
§15.7 lists exactly what real-data work it still needs.

### 15.1 Classification rules (deterministic decision tree)

`core/loss_analysis.py::classify_loss` — one primary class per loss,
first firing rule wins, fired rules recorded in `class_reasons`:

1. **`bad_execution`** — the trade lost money to the plumbing, not
   the model. Fires on ANY of E1 slippage (max |entry|,|exit|
   slippage ≥ 5× expected), E2 funding drag (funding paid ≥ 50% of
   the loss), E3 partial fill (filled < 50% of requested — the
   `min_fill_fraction` ARBITER threshold), E4 queue wait (decision →
   open fill > 20 ticks).
2. **`regime_change`** — R1: regime at exit ≠ regime at entry, both
   known (not UNKNOWN). A flip into UNKNOWN is missing data, not a
   change.
3. **`bad_prediction`** — positive evidence of model failure ONLY.
   P1 overconfidence (in this head/regime/p-bucket the realized
   frequency over ≥ 10 matured outcomes is below the stated p by >
   0.15), P2 out-of-distribution entry (≥ 2 features at |z| ≥ 3, or
   any single feature at |z| ≥ 4, vs the analyzer's running entry
   distribution), P3 misleading signals (an entry feature's
   |contribution| ≥ 2× the mean |contribution| of that feature across
   ≥ 5 past winning trades).
4. **`normal_loss`** — everything else. A loss at stated p is
   expected with probability (1 − p); a single clean 0.9-p loss is
   expected ~10% of the time and is NOT a model failure. This is the
   default, not the exception — the framework never treats every loss
   as a model failure.

Measured on constructed scenarios (Stage 9 tests): clean 0.9-p loss
→ `normal_loss`; slippage 10 bps vs 2.0 expected (ratio exactly 5.0)
→ `bad_execution` (E1); funding 0.6 of a 1.0 loss → `bad_execution`
(E2); filled 2.0/6.0 → `bad_execution` (E3); 30-tick queue wait →
`bad_execution` (E4); ACTIVE → STRESSED → `regime_change` (R1);
0.9-p head realizing 0.5 over 20 outcomes → `bad_prediction` (P1,
bucket n=21, realized 0.476); imbalance 0.9 vs a tight prior
distribution → `bad_prediction` (P2); "flow" contribution 0.5 vs a
0.1 winner mean → `bad_prediction` (P3); UNKNOWN → ACTIVE →
`normal_loss` (no R1).

### 15.2 What a LossAnalysis record carries

Per losing trade: trade id / symbol / side / open+close ts / event
day / realized pnl / entry+exit price / filled+requested qty / exit
reason (stop/target/time); the failed prediction (head = chosen
horizon, stated p, the head's calibration state at entry — skill /
trust / status / n); regime at entry vs at exit (+ changed flag);
OOD flag + flagged features (with z-scores) or `ood_unknown` when <
10 prior entries; misleading signals (feature, entry contribution,
winner mean); overconfidence verdict + bucket (head, regime,
p-bucket, n, realized frequency); execution quality (entry/exit
slippage, expected slippage, slippage ratio, partial-fill ratio,
funding paid + share of loss, queue wait); detector type + its
realized win rate / mean stated p (the MEMORY/OutcomeStore base-rate
angle); primary class + fired rules; data provenance.

Attribution source (found by the e2e test, not assumed): the ARBITER
**decision** is what names the failed head — PREDICTOR re-emits a
consensus every tick, so the consensus alone can be overwritten by a
later one before the fill. The LOSS agent therefore subscribes to
`decision` and takes head/p/evaluation from the BUY/SELL decision
that caused the order (consensus/evaluation are fallbacks).

Expected slippage is size-aware (found by the e2e test): the
evaluator's cost model is sized for its own 0.1 qty, and comparing a
5.0-qty fill's 2.5 bps against it gives a knife-edge ratio of exactly
5.0 — a size effect, not an execution failure. The agent now walks
the **decision-tick book** for the traded qty
(`walk_book`, `core/execution.py`) and uses that as the expected
one-way slippage (evaluation cost/2, then the 2.0 bps default, as
fallbacks). A market order filled on the same book it was decided on
therefore scores ratio ~1.0, as it should.

### 15.3 Monitoring aggregates (measured, SYNTHETIC)

`LossMonitor` (per-head / per-regime / per-detector loss rate vs the
expected rate 1 − mean stated p; overconfidence trend = mean stated
p − realized frequency; execution-cost trend = mean slippage ratio +
mean funding share). Measured in the tests: a head stating 0.9 while
realizing 0.5 over 20 trades shows loss rate 0.50 vs expected 0.10,
excess +0.40 — flagged as a demotion candidate; a calibrated head
(p=0.6, 12/20 wins, loss rate 0.40 = expected 0.40, excess 0.00) is
NOT flagged. Loss rates are over ALL matured trades (1 loss in 20
trades is a 0.05 rate, not 1.0 — asserted explicitly).

Demotion goes through the EXISTING path: `CalibrationMonitor.demote()`
is now the single demotion mechanism (the automatic skill demotion in
`_maybe_transition` was refactored to call it; same status field,
same events list, idempotent). The LOSS agent emits
`quant.loss_feedback` with the evidence (n, loss rate, expected rate,
excess); QUANT re-checks the bar itself (n ≥ 20, excess ≥ 0.15) and
demotes — a weak report (n=5) or an unknown head demotes nothing
(tested). Re-promotion stays the existing skill-based hysteresis
path. No new silent mechanism exists.

### 15.4 Safe online learning — bounds (measured)

`SafeUpdater` (per-head log-odds offsets, `lr=0.05`):
- `MAX_UPDATE_STEP = 0.01` — a proposed step of 0.5 is applied as
  0.01 (damped, drift-tripped); 0.03 → 0.01 (damped, no drift);
  0.005 passes unchanged. A single extreme outcome (p=0.99, y=0,
  proposed −0.0495) is applied as −0.01 and logged.
- `DRIFT_LIMIT = 0.05` — anything above it is damped AND flagged
  `drift_tripped`, never applied silently at full strength.
- Matured outcomes only: `apply_outcome(resolved=False)` raises
  `ValueError`; the analyzer feeds it only from closed trades (an
  open position drives no analysis and no update — tested).
- **No size-up after losses, ever**: `loss_multiplier` is identically
  1.0; `loss_adjusted_risk_per_trade` returns the base risk unchanged
  after any streak. `Survivor.check_order` takes the multiplier and
  raises `ValueError` on anything outside (0, 1] — a caller passing
  1.5 fails closed. Sizing after 3 consecutive losses equals sizing
  before, all else equal (tested at the `size_position` level and at
  the `check_order` level). SURVIVOR reads the multiplier from the
  LOSS agent via the `build_system` wiring (`survivor.loss_source`).
- The bounded offsets are computed, logged, persisted and reported —
  they are NOT injected into the live heads in this stage. The live
  heads keep learning only from their own matured labels; the one
  LIVE effect of loss learning is demotion (§15.3). Auto-applying
  loss-driven offsets to live predictions needs out-of-sample
  validation on real data (Stage 10).

### 15.5 Daily loss report

One typed dict per event-time day (`day = int(ts // 86400)`, the same
day SURVIVOR uses), emitted as `loss.daily_report` at day rollover
and buildable on demand via `LossAgent.daily_report(day)`:
`{kind, day, data_provenance, n_losses, total_loss, counts_by_class,
worst_losses (top 5 by pnl, full analyses), heads/detectors exceeding
expectation, overconfidence_trend, execution_trend, actions_taken
(demotions/feedback sent, damped updates)}`. `render_text` is the
plain-text form Stage 12 renders in Telegram — no Telegram code here.
Measured shape in the tests: 3 losses (pnl −1/−5/−2) →
`counts_by_class {bad_prediction: 0, bad_execution: 1, regime_change:
1, normal_loss: 1}`, `total_loss −8.0`, worst first `l2 (−5.0)`.

### 15.6 End-to-end + relay (measured, SYNTHETIC)

Injected-loser run (hand-built ticks, injected trusted consensus —
the Stage 8 pattern, because the real QUANT path stays UNTRUSTED on
the synthetic edge, §14.7): BUY 6.0 at ts 70 → partial fill 5.0 @
100.025 at 71 → price falls to the stop at 72 → 1 trade, reason
`stop`, pnl **−2.0494** → exactly 1 `LossAnalysis`, class
`normal_loss` (head `very_short`, p 0.9, clean execution, regime
UNKNOWN at entry, no OOD/misleading/overconfidence evidence),
`consecutive_losses 1`, `size_multiplier 1.0`, day-0 report with 1
loss. CLI smoke: synthetic 300 ticks, 0 trades, equity 1000.0, the
`loss_analysis` section present with empty counts.

Relay: run A 0..71 (position open, 0 losses) → stop → run B 72..79
on the same state dir → 1 trade, `stop`, ledger identical to the
uninterrupted run, and the loss records identical (worst losses +
counts by class equal). Two relay bugs found by this test and fixed:
(1) queue wait was measured decision → close (hold time), which
flags every multi-day trade — now decision → open fill; (2) the
captured `calibration_state` compared unequal across a relay only
because monitor tuples become lists in JSON — the agent now captures
contexts in JSON-normal form.

### 15.7 What still needs real data

- **Trust-gate re-tune (Stage 8 §14.7, still open).** The real QUANT
  path essentially never trades on the synthetic edge (very_short
  skill swings −0.10…+0.31, `trusted()` True only at the tick-18000
  checkpoint; 1000-label window caps n_eff ≤ 33.3). All Stage 9
  lifecycle evidence therefore uses the injected-consensus pattern;
  the gate was NOT weakened. Re-tuning needs: live recordings
  (`state/predator/raw/`, the Stage 8 recorder is wired but no live
  run was made), then measuring per-head skill / n_eff / t-stat on
  REAL labels, and only then deciding whether the window (1000),
  `min_n_eff` (20) or the trust thresholds (skill 0.005, t ≥ 2) move —
  with the same OOS discipline as Stages 2–3. This is a
  parent/operator decision; the v2 runtime is NOT wired into the live
  chain (merge decision after Stage 13).
- **OOD reference distribution.** The OOD flag compares entries
  against the analyzer's own running entry distribution, NOT the
  head's training distribution (the EWZ normalizers are not exposed
  per tick). Wiring the head's EWZ stats in is Stage 10 work, once
  real entries exist in volume.
- **Per-head loss-rate bars on real trades.** The demotion bar
  (n ≥ 20, excess ≥ 0.15) and the overconfidence bar (n ≥ 10, gap >
  0.15) were set by judgement on synthetic scenarios, not fitted —
  they need re-checking once real losing trades accumulate (a head
  with 20 real trades is a different evidence base than 20
  constructed ones). Same for the E1 5× / E2 50% / E4 20-tick
  thresholds: sane defaults, not fitted constants.
- **Calibration offsets auto-application.** The bounded offsets are
  computed and reported but not applied to live heads. Enabling that
  needs OOS validation on real data first (Stage 10): apply the
  offset to a shadow head, measure Brier skill vs the live head, and
  only then promote it.
- **Loss volume.** Everything above was exercised on 1–21 trades.
  The monitoring aggregates (per-regime / per-detector rates,
  overconfidence trend, execution-cost trend) only become meaningful
  at tens of resolved trades per bucket — the framework reports
  `insufficient` honestly until then (buckets need n ≥ 10, demotion
  n ≥ 20).

### 15.8 Stage 9 test evidence

New `predator/tests/test_loss_learning_stage9.py` (23 tests:
classification 7, overconfidence/OOD/misleading 3, winner/no-
analysis 1, monitoring 2, no-size-up 1, drift guard 1, in-flight
refusal 1, demotion path 2, persistence 2, report 1, e2e 2).
One existing test updated, not weakened: the Stage 4 agent-
conformance test now expects 13 agents (LOSS joined) — the count
changed because a real agent was added.
**Full suite: 263 passed from the repo root (139.97 s) AND 263 passed
from inside `predator/` (138.34 s)** — `/tmp/pred-stage9-venv`
(Python 3.12.3, pytest 9.2.0, numpy 1.26.4), 28 Nov 2026. Breakdown:
240 Stage 1–8 + 23 new Stage 9. No regressions. All results
synthetic where market data is involved. (Note: the venv is new —
the Stage 8 `/tmp/pred-stage3-venv` was lost with the /tmp reset;
rebuilt from `predator/requirements.txt`.)


---

## 16. Stage 10 — Advanced backtesting (Part 12) (28 Nov 2026)

All numbers below are SYNTHETIC (deterministic generator, planted
flow->price edge; seeds 1/2 unless stated) — no real recorded data
exists yet. The framework is the deliverable; the numbers are what it
measured on the synthetic edge, and the two headline findings are
instabilities, not victories (see §16.3, §16.5). Full machine-readable
report: `predator/stage10_report.json` (regenerable in ~40 s:
`python run_backtest_stage10.py` from `predator/`).

### 16.1 Framework inventory

New pure module `predator/core/backtesting.py` (stdlib only, no I/O, no
network, no wall clock) + `predator/core/collinear_learner.py` +
runner `predator/run_backtest_stage10.py`:

- **Metrics** (`compute_metrics`): the full Part 12 set — win rate,
  profit factor, net expectancy, avg winner/loser, max drawdown,
  Sharpe (trade), Sortino (trade), fees, slippage, turnover, exposure,
  calibration (Brier skill), false-positive rate (p>=0.55), opportunity
  capture rate. Win rate is reported NEXT TO expectancy and max
  drawdown in every rendering (`BacktestReport.render_text`) — a high
  win rate with catastrophic losses cannot be read as a pass.
- **Walk-forward** (`walk_forward_windows`, `run_walk_forward`):
  train -> test -> roll, test starts exactly where train ends, windows
  disjoint by construction (asserted in tests), parameters re-fit only
  on the train slice (the fit function physically receives only train
  ticks). Fold windows are recorded in the result for post-hoc audit.
- **Out-of-sample** (`define_oos_split`, `run_oos`): the split
  (last 20% held out) is defined BEFORE any fitting; `run_oos` slices
  the data so the fit function cannot see held-out ticks. The split
  object (with `declared_before_run: True`) is carried in the result.
- **Monte Carlo** (`monte_carlo`): trade-sequence reshuffle (same
  multiset — reshuffled mean == original mean, asserted in tests) and
  bootstrap resampling; 5th/50th/95th percentiles of net PnL and max
  drawdown over 1000 sims, deterministic given the seed.
- **Ablation** (`ablate_features`, `ablate_perps`): thin wrappers over
  the Stage 2 (`core/ablation.py`) and Stage 3 (`core/ablation3.py`)
  harnesses, same pre-set 0.01 bar. One correction made while wiring
  them: `+both` is now judged on its INCREMENTAL margin vs `+hawkes`
  (Stage 2 rule), not vs base — crediting CUSUM for Hawkes' edge
  would have flipped it to "keep" at n=5000 on a +0.0052 incremental
  margin (see §16.4).
- **Sensitivity** (`sensitivity_sweep`, `detect_cliffs`): one-at-a-time
  sweeps; a cliff is a sign flip or a >50% relative jump between
  adjacent values.
- **Transaction costs** (`CostModel.from_config`): taker 0.0004 / maker
  0.0002 / impact kappa 10 bps from the Stage 7 engine; round-trip
  cost at zero spread is 8 bps. There is NO zero-cost backtest: the
  runner enriches every ledger trade with exact two-leg taker fees
  plus slippage measured against the mid AT the fill tick
  (`run_backtest_stage10.py::_enrich_trades`); `compute_metrics`
  flags `costs_known=False` if a caller passes cost-free trades.
- **Leakage / lookahead guards** (raise, not documentation):
  `FeatureProvenance` + `check_provenance` (max_input_ts > ts raises
  `LeakageError`); `assert_feature_causal` (perturb the future ticks —
  if the feature value at the index changes, it read the future);
  `validate_fill` (fill before order, fill before the latency arrival
  tick, or fill price > 50 bps from the fill tick's own mid raises
  `LookaheadError`); `ReplayUniverse` (fixed BTC/ETH/SOL before the
  run; any other symbol raises `UniverseError`).
- **Regime split** (`regime_for_ticks`, `metrics_by_regime`): every
  metric per QUIET / ACTIVE / STRESSED regime at entry (vol-transition
  detector labelling, thresholds stated in `core/regime.py`); regimes
  with zero trades are reported as `{"n_trades": 0}`, not omitted.
- **Shadow head** (`ShadowCalibration`, `apply_offset`): the Stage 9
  SafeUpdater offsets applied to the live calibrated probabilities in
  parallel; Brier skill live vs shadow on the same matured labels;
  promotion only on a measured win (margin > 0.01, n >= 100). There is
  NO auto-promotion path — the runner reports the recommendation and
  the live head is untouched (and on synthetic evidence a measured win
  is reported but NOT applied, §16.6).
- **OOD wiring** (`head_ewz_reference`, `ood_zscores`, `flag_ood`):
  the head's own EWZ stats (flow/ret mean+sd from `LPI.state_dict`)
  are now recoverable as the OOD reference — Stage 9 §15.7 closed at
  the wiring level; the flag itself keeps the Stage 9 P2 thresholds
  (>= 2 features |z| >= 3, or any |z| >= 4).
- **Trust-gate re-tune** (`retune_trust_gate`): runnable procedure
  over a recordings directory (Stage 1 JSONL -> deterministic replay
  -> `LiveFeed` -> multi-horizon engine -> per-head skill / n_eff /
  t-stat) or an explicit tick list. See §16.9.
- `core/backtest.py` gained a keyword-only `details=True` option
  (report + `ledger` + `equity_curve`); the default return is exactly
  the Stage 2 report dict, so no existing caller changes.

### 16.2 Backtest report — pooled walk-forward (SYNTHETIC)

Runner: `run_backtest_stage10.py`, n=12000 ticks, seed 1, walk-forward
train 4000 / test 2000 / step 2000 (4 folds), single-horizon LPI
(`core/backtest.py`) with two-leg taker fees + fill-tick slippage.
Pooled over the 4 test folds (272 trades): **win rate 0.6507, profit
factor 1.5312, expectancy +1.397 $/trade, net PnL +379.97 $, avg win
+6.19 $, avg loss −7.53 $, max drawdown 7.03% (trade-PnL path),
Sharpe(trade) 0.205, Sortino(trade) 0.153, fees 455.46 $, slippage
242.41 $, turnover 1,138,290.64 $, exposure 2.09, calibration Brier
skill +0.066 (n=7880 matured labels), false-positive rate 0.241,
opportunity capture 0.035**. The 90% win-rate objective is NOT met on
this synthetic edge (0.65 pooled) — investigated, not forced: no
parameter was tuned to chase it, and the report prints win rate next
to expectancy and drawdown precisely so 0.65 with a positive
expectancy is read as 0.65 with a positive expectancy, not as a pass
or a fail on win rate alone.

Out-of-sample (split defined before the run: train 0–9600, held out
9600–12000): 158 trades, **win 0.7722, PF 3.2767, expectancy +3.349,
net +529.17 $, MDD 3.23% (equity curve), calibration skill +0.215** —
materially better than the pooled walk-forward number, which is itself
evidence the headline depends on which window you look at (see §16.3).

Monte Carlo (reshuffle, 1000 sims, seed 0): net PnL p5/p50/p95 all
379.97 $ (reshuffle preserves the trade multiset, so the total is
invariant — the informative percentiles are the drawdown ones);
**max drawdown p5/p50/p95 = 3.11% / 4.57% / 7.26%** (original 7.03%,
near the p95 — the observed trade ORDER was close to the worst
drawdown ordering, not the median one).

### 16.3 Walk-forward instability — the headline finding

Per-fold results (train / test / trades / win / PF / net):

| fold | train | test | trades | win | PF | net ($) |
|---|---|---|---|---|---|---|
| 0 | 0–4000 | 4000–6000 | 128 | 0.656 | 1.56 | +177.19 |
| 1 | 2000–6000 | 6000–8000 | 118 | 0.703 | 1.97 | +268.60 |
| 2 | 4000–8000 | 8000–10000 | 5 | 0.000 | 0.00 | −31.61 |
| 3 | 6000–10000 | 10000–12000 | 21 | 0.476 | 0.62 | −34.21 |

Folds 0–1 are strongly positive; folds 2–3 are negative, and fold 2
barely trades at all (5 trades in 2000 ticks — the model trained on
4000–8000 almost never clears the decision threshold on the next
window). The pooled +379.97 $ is therefore NOT a stable property of
the strategy on this synthetic stream: it is two good windows
outweighing two bad ones. A reader who quotes only the pooled number
is misled; the fold table is the result. Consequence for Stage 11+:
fold-level stability (e.g. fraction of folds with PF > 1) belongs in
the acceptance criteria before any real-data claim, and the fold-2
near-silence needs a diagnosis (decision-threshold behaviour after a
train window whose base rate drifted) — recorded as an open item, not
explained away.

### 16.4 Re-test evidence table (all SYNTHETIC, 0.01 bar)

| Item | Evidence | Verdict |
|---|---|---|
| Hawkes (Stage 2 keep) | n=5000 ablation: base skill_cal +0.0503, +hawkes +0.1142, margin **+0.0640** | **KEEP — re-confirmed** (Stage 2 canonical n=40000: +0.0149; the margin is larger at n=5000, direction identical) |
| CUSUM (Stage 2 reject) | n=5000: +cusum +0.0492, margin −0.0011; +both +0.1194, incremental vs +hawkes **+0.0052** | **REJECT — re-confirmed** (incremental margin still below the bar; the `+both` row is judged incrementally, §16.1) |
| PerpsPrior (Stage 3 keep-as-context) | `validate_forced_flow` n=8000: forced skill −0.169 / −0.285 / −0.340 (cascade / exhaustion / none), confidence 0.3, tradeable_alone False on all three; learned prior OOS skill_cal +0.0106 / +0.0069 / −0.0001 | **REJECT as standalone trigger — re-confirmed**; PerpsPrior stays a context signal (cascade +0.0106 clears the bar, exhaustion +0.0069 does not — same pattern as Stage 3) |
| Perps features (Stage 3 reject) | n=8000: group **reject** (Stage 3 rule). Per-horizon margins: very_short +0.1105, short −0.0340, intraday −0.5367, multi_hour −0.3759. n=20000 re-check: group **reject**, very_short margin −0.0677 (base +0.2707 vs perps +0.2030 — exact Stage 3 reproduction) | **REJECT — re-confirmed**, with an n-dependence warning (see §16.5) |
| Collinearity-capable learner | 9-feature perps pairs, train seed 1 / test seed 2, n=5000: baseline OnlineLogit (lr 0.005, L2 0.01) skill **+0.3102**; ridge (L2 0.1) +0.2686, margin −0.0416; whitened ridge +0.3148, margin **+0.0046** | **REJECT both candidates** — neither clears the 0.01 bar. The whitened learner is the best candidate (+0.0046) but the gain is inside noise; the perps rejection therefore stands on learner evidence too, not just on the MH-engine result. Note the pair benchmark is a different protocol from the MH engine (direct (x, y) training, no warm-up/calibration machinery), so the baseline's +0.31 there does not contradict the engine's perps rejection. |
| Shadow head (Stage 9 offsets) | n=4970 matured labels, SafeUpdater offset −4.7491: live Brier skill **+0.1142**, shadow **−0.7926**, margin −0.9068 | **DO NOT PROMOTE** (see §16.6) |

### 16.5 Perps n-dependence — a warning, not a flip

At n=8000 the perps very_short margin is +0.1105 (a "keep" by the
per-horizon bar); at n=20000 it is −0.0677 (Stage 3's exact numbers).
The feature group's verdict flips sign with n on the SAME generator —
so a small-n perps "win" is not evidence the group works, and the
Stage 3 group rule (keep only if no horizon is worse by > 0.01) is
doing real work here: the group is rejected at both n. Any future
perps re-test on real data must pre-register its n and its horizons
before looking, or the same flip will be re-discovered as a false
positive.

### 16.6 Shadow head + a SafeUpdater finding

The shadow head lost decisively (live +0.1142 vs shadow −0.7926 on
n=4970) and was NOT promoted — the live head is untouched. The reason
is instructive: the SafeUpdater's cumulative offset reached **−4.7491**
after 4970 matured outcomes. The per-step cap (0.01) bounds one
outcome; NOTHING bounds the cumulative offset, so thousands of small
same-sign steps walk the shadow probability to ~0.009 and destroy it.
That is a real design gap in `SafeUpdater`, found by the shadow
comparison, not by inspection: **Stage 11 follow-up — bound the
cumulative offset (e.g. ±0.5) and/or add decay, before any
auto-application is considered.** The runner also enforces the
synthetic-evidence rule: even a measured shadow win on synthetic
labels is reported but NOT applied in production (real-data OOS
confirmation required, Stage 9 §15.7).

### 16.7 Parameter sensitivity — learning rate

OOS calibrated Brier skill of a frozen LPI vs learning rate
(train seed 1 / test seed 2, n=5000): lr 0.001 → +0.2277, 0.002 →
+0.2318, 0.005 → +0.2238, 0.01 → +0.1957, 0.02 → +0.1067, 0.05 →
−0.0591. Flat plateau at 0.001–0.005 (the Stage 3 per-head config
lives here), steady decline above 0.01, and a **CLIFF between 0.02
and 0.05: skill flips sign (+0.1067 → −0.0591)**, flagged by
`detect_cliffs` as a sign flip. The cliff is the measured reason the
production heads use flat low LRs — a hot LR is not a tuning choice,
it is a sign flip away from a working model.

### 16.8 Leakage-guard proof (constructed violations, all caught)

- Leaky feature (uses the next tick's mid): `assert_feature_causal`
  raises `LeakageError` (value changes when future ticks are
  perturbed ×1.5); the causal rolling-mean feature passes unchanged.
- Future-dated provenance row (ts=10, max_input_ts=12):
  `check_provenance` raises `LeakageError`.
- Lookahead fill (priced from the ts=100 book, filled at ts=10):
  `validate_fill` raises `LookaheadError`; a fill before its order
  also raises; an honest fill (next tick's own book, at its mid)
  passes.
- Universe: `DOGEUSDT` refused by `ReplayUniverse.check` and by the
  constructor; the fixed universe BTC/ETH/SOL is asserted in tests.
  The runner records all six guard outcomes in the report
  (`leakage_guards`: causal passes, leaky caught, provenance caught,
  lookahead caught, honest passes, universe fixed).

### 16.9 Trust-gate re-tune procedure + verdict on available data

`retune_trust_gate(recordings_dir=...)` was run against
`state/predator/raw/`: **the directory does not exist — no live run
has ever been made, so there are no real recordings and no real labels
to measure.** Verdict **NO_CHANGE** ("no recordings found … the gate
cannot be re-tuned"). The exact live-run command the operator must
execute to produce the real input is recorded in the report and in
the procedure's output: `cd predator && python run_paper_v2.py
--mode live` (then re-run `python run_backtest_stage10.py
--retune-only`). The procedure itself was exercised on synthetic ticks
(n=8000) and reproduces the §14.7 pattern: very_short skill +0.0543,
n_eff 33.3, t 0.31, trusted False; short −0.0219 / n_eff 25.6 / t −0.18;
intraday n_eff 7.9; multi_hour skill −0.272 / n_eff 1.2 — verdict
NO_CHANGE on synthetic evidence by design (candidates are hypotheses
only; a real-data candidate needs OOS confirmation on the second half
of the real labels before it is even recommended). **The gate was not
weakened.** The re-tune remains blocked on the operational live run —
a parent/operator decision; the v2 runtime is NOT wired into the live
chain.

### 16.10 Regime-specific performance (SYNTHETIC, pooled WF trades)

| regime at entry | trades | win | PF | net ($) | MDD |
|---|---|---|---|---|---|
| QUIET | 48 | 0.604 | 0.98 | −3.49 | 6.69% |
| ACTIVE | 171 | 0.620 | 1.38 | +183.23 | 6.31% |
| STRESSED | 53 | 0.793 | 3.58 | +200.23 | 1.85% |
| UNKNOWN | 0 | — | — | — | — |

The strategy does NOT win everywhere: QUIET is net-negative (PF
0.98) while STRESSED carries the result (win 0.79, PF 3.58). On this
synthetic stream the edge lives in volatile regimes — a pooled win
rate of 0.65 would hide that. Real-data re-confirmation is Stage 10's
standing open item (no real recordings yet).

### 16.11 OOD reference wiring — closed at the wiring level

`head_ewz_reference(lpi)` recovers the head's own EWZ (flow/ret)
mean+sd from `LPI.state_dict()`; `ood_zscores` + `flag_ood` apply the
Stage 9 P2 thresholds against that reference. Tested: an entry at the
reference mean is not OOD; a +4σ flow entry is flagged. What is NOT
yet done: the LOSS agent still uses its own running entry
distribution at runtime — swapping in the head reference is a
one-line wiring change once real entries exist in volume (the
reference needs a warmed head; on a cold head the EWZ stats are
meaningless). Recorded as a Stage 11 wiring item, not a Stage 10 gap:
the reference, the scorer and the flag all exist and are tested.

### 16.12 Stage 10 test evidence

New `predator/tests/test_backtesting_stage10.py` (24 tests): metrics
(known values, empty, calibration/FPR), cost model (no zero-cost),
report render + JSON round-trip, walk-forward windows disjoint +
fit-sees-train-only, OOS split defined before the run + fit never sees
held-out ticks, Monte Carlo sanity (reshuffled mean == original mean,
percentiles ordered, bootstrap mode), ablation Hawkes direction +
CUSUM reject + control negative, sensitivity surface + constructed
cliff, leakage guards (leaky/causal/provenance/lookahead/honest/
universe), regime-split reporting, shadow head (no promotion without
a win, no promotion below min_n, promotion on a measured win),
re-tune procedure (synthetic NO_CHANGE + empty-dir NO_CHANGE),
collinear benchmark (9-feature pairs, verdict present), OOD wiring.
**Full suite: 287 passed from the repo root (148.14 s) AND 287 passed
from inside `predator/` (147.36 s)** — `/tmp/pred-stage9-venv`
(Python 3.12.3, pytest 9.2.0), 28 Nov 2026. Breakdown: 263 Stage 1–9
+ 24 new Stage 10. No regressions, no existing test touched (one
existing module extended: `core/backtest.py` gained the keyword-only
`details` option, default behaviour unchanged). All results synthetic
where market data is involved.

## 17. Stage 11 — Prop-firm compatibility adapter (Part 13) (28 Nov 2026)

All numbers below are SYNTHETIC (deterministic generator, planted
flow->price edge; same walk-forward as Stage 10, seeds 1/2) — no real
recorded data exists yet. Full machine-readable report:
`predator/stage11_report.json` (regenerable in ~2 s:
`python run_backtest_stage11.py` from `predator/`).

### 17.1 Rule inventory (all in `core/propfirm.py`, each independently enableable)

| # | Rule | Enforcement | Latching |
|---|---|---|---|
| 1 | daily drawdown (static vs trailing) | `update_equity` on every equity observation; trailing vs intraday peak, static vs day-start | yes — manual reset only |
| 2 | overall drawdown (static vs trailing) | same; trailing vs all-time peak, static vs initial capital | yes — manual reset only |
| 3 | profit target | equity >= initial × (1 + target) sets `target_reached` (+ ts); reported, never auto-stops | no |
| 4 | max leverage | new-order notional / equity <= max (independent of SURVIVOR's cap; stricter binds) | no |
| 5 | position limits | per-symbol notional, total notional, max open positions (from fills seen) | no |
| 6 | minimum trading days | distinct event-time days with a trade opened (counted, never assumed) | no |
| 7 | news | no new positions within `window_s` either side of a high-impact event from the MACRO provider; NoOp provider => rule inert, reports `no_calendar_data`, challenge marks news UNEVALUATED (never passed, never failed) | no |
| 8 | weekend | no new positions Fri `friday_close_hour`:00 UTC → Mon `monday_open_hour`:00 UTC (event time); `flat_before_weekend` only REPORTS open positions, never closes them | no |
| 9 | consistency | no single event-time day > `max_day_share` of total profit (only when total > 0; otherwise not-applicable) | no |

WIRING (recorded decision): the adapter sits AFTER SURVIVOR —
ARBITER decides, SURVIVOR approves via `check_order`, and only then
does `PropFirmAdapter.check_order(survivor_result, ...)` run. An
order is approved only when BOTH approve. SURVIVOR's veto is
absolute and is passed through verbatim (its reason is preserved,
the adapter only adds that it never overrides SURVIVOR); an adapter
approval without a SURVIVOR approval is not an approval. The
adapter never sizes, never places or closes an order — it gates NEW
positions only. Drawdown breaches are detected in `update_equity`
(eager, like SURVIVOR's halt check), not only when an order is
attempted, and latch until `manual_reset` (SURVIVOR's manual-resume
discipline; the breach stays in history).

TRAILING MATH (exact, tested): peak = highest equity ever seen;
day_peak = highest equity on the current event-time day; day_start =
equity at the first update of the day. Trailing DD = (peak −
equity)/peak; static daily = (day_start − equity)/day_start; static
overall = (initial − equity)/initial. All fractions of the
REFERENCE equity, never of the falling equity (dividing by the
current equity would shrink the measured drawdown as the account
falls). Tests prove the distinction: at peak 1100 / equity 1040 /
day-start 1000, trailing daily breaches (5.45% > 5%) while static
does not (+4% on the day); at peak 1100 / equity 950, trailing
overall breaches (13.6% > 10%) while static does not (−5%).

CONFIG: `PropFirmRules` (nested dicts, `from_dict` / `to_dict` /
env vars `PROPFIRM_*` / JSON). Unknown keys raise — a typo'd rule
name never silently drops a rule. YAML loading uses a stdlib-only
subset parser (`_parse_yaml_subset`) because PyYAML is not in
`requirements.txt` or the test venv; anything outside the subset
raises instead of mis-parsing. Template:
`predator/config/propfirm_example.yaml` (daily 5% trailing, overall
10% trailing, target 8%, leverage 3x, per-symbol 100%, total 150%,
max open 3, min days 5, news 30 min high-impact, weekend Fri 21:00
→ Mon 01:00 UTC, consistency 30%).

### 17.2 Firm-rule sourcing — honesty note

NO real firm's rules are hardcoded, named, or claimed anywhere in
this stage. The template values are labelled EXAMPLE in the file
header and in every report. No firm is named as permitting automated
trading: the module docstring and the template both state the
operator MUST check the firm's current official documentation
before using any rule set (firms change rules; many forbid
automated / copy trading outright). No web research into any
specific firm's published rules was done for this stage, so there
is nothing to cite — if a future operator loads a firm's published
rules, the config carries `source` + `source_date` fields (accepted
and preserved by `from_dict`) so the provenance is auditable, and
the values must be marked "as published on <date>, verify before
use".

### 17.3 SafeUpdater cumulative-offset bound (Stage 10 follow-up)

The Stage 10 finding is closed. `SafeUpdater` gains
`MAX_CUMULATIVE_OFFSET = 0.5` (log-odds units; at p=0.5 that moves
the probability to 0.62/0.38 — a meaningful but bounded
correction): `apply_outcome` clamps the cumulative offset per head
to ±0.5, applying a step partially up to the cap and logging it as
`capped`. Optional per-outcome `decay` (default 0.0, off) shrinks
the existing offset by (1 − decay) before each step — an
additional bound, not a replacement. Persisted offsets from before
Stage 11 are clamped on load (`from_state`), so no restored state
can carry an unbounded offset (the Stage 10 shadow value −4.7491
loads as −0.5).

EVIDENCE (measured, in the test suite and the runner): 5000
same-direction matured outcomes (p=0.9, y=0 — the Stage 10 failure
mode) end at offset −0.5 exactly, max |offset| 0.5, 4951 capped
events; the unbounded walk would have been −50.0. The mirror
sequence ends at +0.5. With decay 0.1 the offset converges to the
fixed point −0.1 and fades back toward 0 once the streak stops.
The per-step cap (0.01) and drift guard (0.05) are unchanged; the
Stage 9 tests that assert them still pass unmodified.

### 17.4 Backtest validation (Stage 10 framework, SYNTHETIC)

Runner `run_backtest_stage11.py` re-runs the Stage 10 pooled
walk-forward (n=12000, 4 folds, 272 trades) and replays its trades
+ chained equity curves through `validate_challenge`. The replay
gates trades against a FILTERED equity path (curve minus the drift
between unfiltered and admitted closed PnL — the intraday shape is
kept; one documented residual remains: the unfiltered curve's
unrealized mark of a blocked trade while it would have been open,
bounded by one trade's open PnL, ~$3.06 here — the filtered final
equity is $1409.35 vs $1406.29 = 1000 + admitted net).

(a) EXAMPLE TEMPLATE — verdict PENDING (not a pass, not a breach):
no drawdown breach, but the profit target was never reached
(because no trade was admitted) and 0/5 trading days were met.
(b) BINDING RULE: per-symbol notional cap 100% — first block at
ts=4009 (notional $1999.85 vs budget $998.81). The backtest sizes
through SURVIVOR's Stage 2 `size()` (leverage cap only, no
exposure caps), so its trades carry ~2x-equity notional and the
example cap blocks all 272 of them.
(c) COST OF THE RULES: 272 → 0 admitted, net PnL +$379.97 →
$0.00, foregone profit +$379.97 (all of it), win rate 0.6507 → 0.0.
Baseline sanity: with every rule disabled, 0 trades blocked,
foregone $0.00 — the adapter adds vetoes, never invents trades.

SIZING-COMPATIBLE VARIANT (same replay, position limits and
leverage loosened to 3x — the backtest's sizing envelope — so the
remaining rules can be exercised; a measurement device, not a
different claim): verdict FAILED. Binding rule: trailing daily
drawdown breach at ts=10006 (5.06% > 5%, peak $1487.06 →
$1411.87), which latched and blocked the losing tail. 272 → 252
admitted (20 blocked); net PnL +$379.97 → +$406.29, foregone
−$26.32 (NEGATIVE — the blocked trades were net losers, so the
rules saved $26.32 on this data); win rate 0.6507 → 0.6627, PF
1.5312 → 1.6407, MDD 7.03% → 5.25%. Profit target reached (True).
Other failures: min trading days 1 < 5, and consistency violated
(day 0 contributed 100.0% of total profit vs the 30% limit).
Both remaining failures are properties of the synthetic run, not
of the rules: the whole 12000-tick run spans ONE event-time day
(12000 s < 86400 s), so a 5-day minimum cannot be met and all
profit necessarily falls on one day. A multi-day run is needed
before min-days / consistency can be measured non-trivially —
recorded as a Stage 12/13 validation item, not claimed here.

### 17.5 Test evidence

New `predator/tests/test_propfirm_stage11.py` (25 tests): daily DD
trailing follows the peak / static uses day-start, overall DD
trailing vs static, breach latching + manual reset, profit target
detection, leverage cap, position limits (per-symbol / total / max
open, incl. close frees the slot), min trading days counted,
consistency on a dominant day / balanced days / non-positive total,
news blocks near a canned high-impact event (29 min in, 31 min
out, after-event too) and ignores a medium event, news inert with
NoOp data (challenge: unevaluated), weekend blocks Friday-late /
Sat / Sun / Monday-before-01:00 on event time and not Friday 20:00
or Monday 01:00, SURVIVOR supremacy (halt => adapter blocks with
SURVIVOR's reason verbatim; forged non-approval => no order; both
approve => approved; adapter veto on a SURVIVOR approval still
blocks), SafeUpdater bound (5000 outcomes => ±0.5, decay fixed
point, legacy-offset clamp on load), config (example template
loads + round-trips, unknown top-level/nested keys rejected,
disabled rules inert, single-rule disable, env vars, JSON),
adapter state round-trip, `validate_challenge` binding-rule
identification (consistency + daily-drawdown scenarios), committed
`stage11_report.json` structure + foregone-profit arithmetic.
**Full suite: 312 passed from the repo root (148.56 s) AND 312
passed from inside `predator/` (149.58 s)** — `/tmp/pred-stage9-venv`
(Python 3.12.3, pytest 9.2.0), 28 Nov 2026. Breakdown: 287 Stage
1–10 + 25 new Stage 11. No regressions, no existing test touched
(one existing module extended: `core/loss_analysis.py` gained the
cumulative cap + decay, per-step cap and drift guard unchanged).
All results synthetic where market data is involved.

## 18. Stage 12 — Telegram control panel (Part 14) + prop-firm wiring (28 Nov 2026)

All market results below are SYNTHETIC (hand-built ticks, planted
edges) — no real recorded data exists yet. The v1 `telegram_ui/` is
UNTOUCHED; the v2 panel is a separate implementation
(`core/agents/telegram_panel.py`, stdlib only — no python-telegram-bot
dependency, so the v1 F-01 httpx/proxy crash class cannot recur here;
the live transport is stdlib `urllib` long-polling with proxy handling
disabled by default).

### 18.1 Command inventory (all 25 Part 14 commands + /confirm)

Every command reads LIVE runtime state through
`RuntimeStateProvider` (a `PaperRuntime` adapter). Where a source has
no data yet the reply SAYS SO — no number is ever invented.

| Command | Data source (live) |
|---|---|
| /start, /help | static command list + PAPER mode note |
| /status | `report()` (mode, ticks, equity, halt, feeds) + prop-firm verdict + MEMORY rows + MACRO availability |
| /dashboard | `report()` + skill table + today's ledger rollup + risk + feed health + prop-firm verdict |
| /balance | `report()` equity / cash / peak / unrealized / fees / funding (+ funding status) |
| /positions | `report()` open position + working order |
| /performance | ledger (win rate, PF, expectancy, avg win/loss) + Stage 10 metrics + Stage 11 verdicts from the committed reports |
| /profit | ledger realized PnL (total + today) + unrealized + fees + funding |
| /history | ledger, last 10 closed trades |
| /analysis | QUANT skill table + PREDICTOR consensus regime |
| /signals | PREDICTOR `last_consensus` + ARBITER `last_decision` |
| /market | RADAR `last_tick` (mid/bid/ask/spread) + last funding rate + feed health |
| /opportunities | HUNTER `detector_status()` + EVALUATOR `OutcomeStore.summary()` |
| /confidence | per-head monitor summaries (status, trusted, skill, n, n_eff, t, p, demotions) + heads over loss rate |
| /risk | halt state, daily-loss/drawdown vs limits, loss streak + size multiplier, error counts, prop-firm verdict/breaches/news |
| /drawdown | equity/peak/current drawdown/day-start + SURVIVOR limits + prop-firm equity/peak/verdict |
| /exposure | open position notional + leverage vs caps (per-symbol 60% / total 150% / correlation-adjusted 100%; pairs assumed 0.85 until measured) |
| /pause | typed `risk.control` halt (manual-halt semantics) |
| /resume | typed `risk.control` resume (manual-resume-only) |
| /closeall | confirm-gated: `risk.control` halt + `order.close_all` (see §18.6) |
| /shutdown | confirm-gated: `risk.control` halt + runtime stop flag |
| /restart | confirm-gated: `risk.control` halt + runtime restart flag |
| /report | Stage 9 `render_text(loss.daily_report)` for the current event day |
| /daily | ledger rollup for the current event day + loss summary |
| /weekly | ledger rollup for the last 7 event days + per-day PnL |
| /confirm | executes a pending one-time code (see §18.2) |

### 18.2 Security proof summary

- **Auth.** Authorized IDs come ONLY from `TELEGRAM_AUTHORIZED_USER_ID`
  (comma-separated); unset/unparsable => NOBODY is authorized (fail
  closed — proven by `test_build_panel_from_env_missing_credentials`).
  A stranger gets NO reply and NO acknowledgement of the system
  (`STRANGER_REPLY = None`); the test asserts silence for /dashboard,
  /balance, /positions, /status, /help, /closeall and /confirm, and
  asserts no system data (equity, entry price, authorized id) appears
  in the audit entries for the attempt.
- **Secrets.** The token lives ONLY in `TELEGRAM_BOT_TOKEN` (env); the
  panel never holds it (the transport does), it is never logged (the
  HTTP transport logs only the method name, never the URL), never in
  state, never in the audit log (test asserts the audit blob contains
  no token reference). Tests use NO token at all (MockTransport).
- **Rate limiting.** 30 commands/user/60 s AND 10/user/command/60 s
  (sliding windows, injectable clock). Proven: 10× /status pass, 11th
  is rate-limited while /balance still works; 30 mixed commands pass,
  31st is limited; the bucket refills after the window.
- **Confirmations.** /closeall, /shutdown, /restart NEVER execute bare
  (test asserts zero provider calls after each bare command). Codes
  are 4 hex chars, TTL 300 s, single-use, bound to the requesting user:
  wrong code / wrong user / expired code / reused code all fail with
  "Invalid or expired code" and zero executions (all four proven).
- **Audit log.** JSONL under `state/predator/telegram_audit.jsonl`
  (gitignored runtime state): ts, ts_epoch, user_id, authorized,
  command, args, result, detail — every attempt incl. refused
  strangers and rate limits. Test asserts the file exists with
  complete fields for ok / confirmation_required /
  refused_unauthorized entries.
- **SURVIVOR supremacy.** The panel has NO code path to an order, a
  fill, or a sizing decision. It can only read state, publish
  `risk.control`, publish `order.close_all`, and set the runtime
  stop/restart flags. /pause and /resume map to the typed
  `risk.control` halt/resume (manual-resume-only semantics preserved).

### 18.3 Notifications (12b)

`PanelEventBridge` translates bus messages (passive subscriber, NOT
an agent — never registered in `build_system`, so a bridge failure
cannot stall the tick loop): `order.fill` open/close -> entry/exit
(incl. stop/target/time/manual_close_all reasons); `opportunity.evaluated`
at or above the ARBITER gate (p >= 0.55, expected net return >= 1 bp)
-> opportunity; `opportunity.candidate` of high-severity types
(liquidation_cascade, funding_dislocation, spot_perp_divergence,
cross_exchange_inefficiency, emerging_regime_change,
volatility_transition) -> anomaly; `risk.halt` / `order.veto` ->
risk warning; `loss.daily_report` -> daily report (Stage 9
`render_text`); `note_error` -> system error. Delivery is
`PanelNotifier`: synchronous `put` (never raises), bounded queue
(1000, oldest dropped + counted), per-kind rate limits
(opportunity 5/60 s, entry 10/60 s, exit 10/60 s, risk 10/60 s,
anomaly 5/60 s, error 5/60 s, daily 1/day — over-limit dropped +
counted), retry with backoff 1 s doubling to 60 s, failed sends
re-queued at the FRONT (order preserved). Proven: exact message
kinds for each event type, below-gate evaluations and routine
detector types produce silence, 6th opportunity in a window is
dropped + counted, other kinds unaffected, overflow drops the oldest
+ counts.

### 18.4 Outage resilience (12d) — PROVEN

`test_outage_mid_run_engine_keeps_trading_queue_drains`: the
transport is killed mid-run (after the tick-71 fill) while the
runtime keeps stepping ticks 72–80 — ticks advance (72 -> 80) while
Telegram is down, the entry notification queues (never lost, never
sent), and on reconnect the queue drains exactly once (one
"SIMULATED TRADE OPENED" delivered, zero duplicates). The engine
finishes with its position open and 1+ fills; zero crashes. The
panel runs as an isolated asyncio task: `run_panel` catches every
transport failure, logs, backs off (1 s doubling to 60 s) and
retries; the notifier has its own independent retry loop. Engine
starts WITHOUT Telegram: `build_panel_from_env` returns None when
the token or user id is absent and `run_paper_v2.py --telegram`
prints "telegram: not configured — running WITHOUT Telegram" and
runs the engine alone (verified on the CLI, 28 Nov 2026).

### 18.5 Prop-firm wiring (12e — Stage 11 deferred item 3, CLOSED)

`run_paper_v2.py --propfirm <path>` enables the adapter; disabled by
default (`rt.propfirm is None`, `propfirm_configured: False`).
Wiring: `PaperRuntime` builds the `PropFirmAdapter` (rules via
`load_rules`, MACRO provider from the runtime's MacroAgent) and sets
it on `SurvivorAgent.propfirm`. In `_on_decision`, AFTER
`sv.check_order` approves, the adapter's `check_order` runs on the
approved qty × price_ref notional; only BOTH approvals emit
`order.approved` — an adapter veto emits the same `TOPIC_VETO` the
engine already handles. A SURVIVOR veto returns before the adapter
is consulted (`n_checked` stays 0 — proven). The adapter sees the
same equity stream (eager breach detection on `TOPIC_EQUITY`) and the
same fills (`TOPIC_FILL` -> `note_fill` / `note_close_pnl`). Its
state persists as `core_propfirm_<name>` in the state store (relay
proven: n_checked/n_blocked/blocked_trades survive a restart).
Evidence (SYNTHETIC, hand-built ticks, planted edge): tight
per-symbol cap 50% blocks the SURVIVOR-approved 6.0 order (notional
~$600 vs $500 budget) — 0 trades, 0 fills, `n_checked=1,
n_blocked=1`, veto reason names the per-symbol cap; the EXAMPLE
template passes the same order (60% < 100% cap) — 1 trade, target
close, `n_blocked=0`, challenge verdict `failed` only on the 1-day
consistency property (one winning day = 100% of profit), not on any
order the adapter blocked. `report()` gains `propfirm` (challenge
status) + `propfirm_configured` + `shutdown_requested` /
`restart_requested`.

### 18.6 Close-all path (and a measured bus-ordering fact)

`/closeall` (confirmed) publishes `risk.control` halt FIRST, then
`order.close_all` (new topic, `messages.py`). EXECUTION records the
request and, on the next snapshot tick, cancels the working order and
closes the open position through `_close_position` — the SAME
`acct.close` + `order.fill` code as a stop/target/time exit (the
inline close block was refactored into that single helper, no
behaviour change to the existing exits), so SURVIVOR / ARBITER /
LOSS see the close exactly as any other exit (ledger reason
`manual_close_all`; SURVIVOR's position book is flat afterwards —
proven on the real runtime). A close is risk-reducing, not a new
position, so it needs no SURVIVOR approval; the halt first is what
stops a new entry opening meanwhile. MEASURED: the bus delivers a
round's messages CONCURRENTLY (`orchestrator.pump` gathers them), so
a close request published just before a tick may be processed after
that tick's snapshot — the close lands within the next couple of
market ticks, not guaranteed on the very next one. The panel replies
say "within the next couple of market ticks" and the test steps two
ticks. The close-request flag itself is in-memory only by design: the
accompanying `risk.control` halt DOES persist, so a relay restart can
open nothing new; the operator re-issues the close if the restart
lands first (documented in the code).

### 18.7 Bugs found en route (fixed, not worked around)

1. **Busy-loop poll starvation (real).** `run_panel` with a
   fast-returning transport (MockTransport) spun `poll()` with no
   sleep and starved the engine task — the debug run printed nothing
   in 40 s. Fixed with a 0.05 s idle sleep when a poll returns no
   updates (the real long-poll blocks server-side, so this costs
   nothing in production). The outage test was also shortened (ticks
   0–80 instead of 0–129) so it proves the same property faster.
2. **Close-all intra-tick ordering (measured, §18.6).** The first
   version of the closeall test stepped one tick and found the
   position still open — concurrent bus delivery, not a panel bug.
   Documented + test allows two ticks.
3. **Test-driver `_RuntimeStop` leak (test-only).** The manual tick
   driver called `_step_tick` directly, so the shutdown flag raised
   out of the driver instead of being caught by `run()`; the driver
   now catches it and stops cleanly.

### 18.8 Test evidence

New `predator/tests/test_telegram_stage12.py`: 32 tests — all 25
commands return real data (from a canned state built from an actual
PaperRuntime lifecycle report: 1 trade, target close, entry
100.025); missing-source honesty (no trades / no consensus / no tick
=> explicit "no data" replies); auth (stranger silence + audit,
env parsing, missing-credentials None); rate limits (per-command,
per-user, refill); confirmations (bare never executes, confirmed
executes, single-use/user-bound/expiring); audit log persistence +
fields; notifications (translation matrix, gate silence, rate-limit
counts, overflow); outage resilience (12d, §18.4); real-runtime
control (pause/resume/closeall incl. `manual_close_all` ledger
reason + SURVIVOR book flat; shutdown flag stops after the current
tick); prop-firm wiring (block / pass / never-unblock-veto /
disabled-by-default / relay persistence); provider reads on a real
runtime (skill table, feed health, loss summary, market snapshot).
**Full suite: 344 passed from the repo root (153.24 s) AND 344 passed
from inside `predator/` (150.31 s)** — `/tmp/pred-stage9-venv`
(Python 3.12.3, pytest 9.2.0), 28 Nov 2026. Breakdown: 312 Stage
1–11 + 32 new Stage 12. No regressions, no existing test touched
(three existing modules extended additively: `messages.py` gained
`TOPIC_CLOSE_ALL`; `execution_agent.py` gained the close-all request
+ the shared `_close_position` helper; `survivor_agent.py` gained
the optional post-SURVIVOR prop-firm gate; `paper_runtime.py` gained
the `--propfirm` wiring, shutdown/restart flags and the prop-firm
report section). Also 32/32 with hostile bracketed-IPv6 `no_proxy`
set. All results synthetic where market data is involved.

---

## 19. Stage 13 — Hardening + docs (Parts 15 + 18) (28 Nov 2026)

Final stage. No live run, no merge to main, no wiring of the v2
runtime into the never-stop chain. All numbers below are measured in
this stage unless marked SYNTHETIC.

### 19.1 Full suite in a fresh venv (both invocations)

Venv built from `predator/requirements.txt` (NOT a reused `/tmp`
venv — earlier stages lost `/tmp` venvs to resets):
`~/workspace/pred-stage13-venv` (Python 3.12.3, pytest 9.2.0).
Resolved: numpy 2.5.5, python-telegram-bot 22.8, python-dotenv 1.2.4,
websockets 17.4, aiohttp 3.14.5, pytest-asyncio 1.5.0.

| Run | Command | Result |
|---|---|---|
| Root, pre-Stage-13 code | `python -m pytest predator/tests/ -q` (repo root) | **344 passed, 142.52 s** |
| Inside `predator/`, pre-Stage-13 code | `python -m pytest tests/ -q` | **344 passed, 143.68 s** |
| New Stage 13 tests only | `pytest tests/test_hardening_stage13.py -q` | **6 passed, 0.48 s** |
| Root, final code | `python -m pytest predator/tests/ -q` | **350 passed, 199.20 s** |
| Inside `predator/`, final code | `python -m pytest tests/ -q` | **350 passed, 284.27 s** (VM-throttle-inflated; the pre-Stage-13 inside run was 143.68 s) |

(Final-run times recorded in `DEVELOPMENT_STATUS.md` Stage 13.)
No test was weakened. One test bug found and fixed in the new file
itself (not the product): the no-position close test built an
`ExecutionAgent` with no bus, and the snapshot handler emits
`account.equity` — `RuntimeError: execution: no bus attached`. The
test now attaches a `MessageBus`, as the other relay test does.

### 19.2 Secrets scan (whole tree + workflows + config)

`grep -rniE` for BotFather token shapes (`[0-9]{9}:[A-Za-z0-9_-]{30,}`),
secret assignments (`api_key|password|private_key|client_secret =
"..."`), and PEM private-key markers, across `predator/` (`.py`,
`.md`, `.txt`, `.yaml`, `.json`, `.example`) + `.github/workflows/` +
`predator/config/`: **zero hits.**

Allowed occurrences, listed explicitly (the scan test allowlists
exactly these shapes):

- Env-var NAMES only: `TELEGRAM_BOT_TOKEN` (15 occurrences),
  `TELEGRAM_AUTHORIZED_USER_ID` (15), `TRADING_MODE` (10),
  `LIVE_TRADING_ENABLED` (12), `INITIAL_CAPITAL` (5),
  `PROPFIRM_*` (4), `BINANCE_*` (6) — all read via
  `os.environ.get(...)`, never assigned a value.
- `.env.example`: `TELEGRAM_BOT_TOKEN=<placeholder>` — verified by
  inspection (no digits, no colon, 31 chars, placeholder-shaped);
  cannot be a real BotFather token. Unchanged since the Stage 0
  audit, which also found placeholders only.
- Clearly-fake test values: `"SECRET"` (redaction assertion in
  `test_core.py`), `"fake-token-for-test-only"`
  (`test_telegram_stage12.py`), `"123456:" + "A" * 35` built at
  runtime in `test_core.py` / `test_data_layer.py` (never a literal
  token — 6 digits, not 9, so it does not match the token shape).
- Workflow files: only `${{ github.token }}` / `${{ secrets.* }}`
  references and the comment "aucun secret requis" — no literal secret.

**Finding (fixed): the Telegram audit log was NOT gitignored.**
Stage 12 claimed `state/predator/telegram_audit.jsonl` was gitignored;
`git check-ignore` proved otherwise — `.gitignore` covered only
`state/predator/raw/` and `state/predator/*.db*`. The log (user ids +
command history) was committable. Fixed: the line is now in the repo
`.gitignore`, and `test_telegram_audit_log_is_gitignored` enforces it.
The scan itself is now a test (`test_no_secrets_in_tree` +
`test_env_example_token_is_placeholder_not_real`), so a future commit
cannot smuggle a token in.

### 19.3 Dependency audit (`predator/requirements.txt`)

| Dependency | Used by | Verdict |
|---|---|---|
| `python-telegram-bot>=21` | v1 `telegram_ui/` only (live bot on `main`) | Used (v1). v2 panel is stdlib-only — the F-01 httpx/proxy crash class cannot recur in v2 (panel imports: asyncio, json, logging, os, secrets, time, urllib, collections, datetime, pathlib — stdlib only, verified). |
| `python-dotenv>=1.0` | v1 `config.py` `.env` loading (optional import, try/except) | Used (v1). |
| `pytest>=8` | test runner | Used. |
| `numpy>=1.26` | `core/calibration.py`, `core/regime.py` (+ v1 HMM/features) | Used. |
| `websockets>=12` | adapters (lazy import), probes, live check, v1 market data | Used. |
| `aiohttp>=3.9` | adapter REST transport (lazy import in `data/adapters/base.py`) | Used. |
| `pytest-asyncio>=0.23` | `@pytest.mark.asyncio` in `test_data_layer.py` | Used. |

All seven are used; none is unused. All carry `>=` minimums with no
lockfile (audit F-19, still open): pinning exact versions is
operator/CI work — a `requirements.lock` generated on the deployment
runner. Recorded, not fixed here, because a lock generated on this VM
would not be the deployment runner's lock.

### 19.4 Launch-command end-to-end check (clean state dirs, fresh venv)

Driver: `/tmp/stage13_launch.py` (builds a 130 s synthetic Stage 1
JSONL recording: 261 events = 130 books + 130 trades + 1 Funding).
State dirs under `/tmp/stage13-launch/` (fresh, never reused).

| # | Command | Result |
|---|---|---|
| 1 | `run_paper_v2.py --mode synthetic --ticks 1500` | exit 0; `trades=0 fills=0 equity=1000.0 drawdown=0.0 halted=False` |
| 2 | `run_paper_v2.py --mode recorded --recording rec.jsonl` (run A) | exit 0; same line as #1 |
| 3 | Same, run B (fresh state dir) | exit 0; identical line — deterministic replay |
| 4 | Relay: `--ticks 86`, then `--ticks 44 --skip 86` (same state dir) | exit 0 both; same line — relay resumes cleanly |
| 5 | `--mode synthetic --ticks 200 --telegram` (no env vars) | exit 0; `telegram: not configured — running WITHOUT Telegram` + warning log; engine runs |
| 6 | `--mode synthetic --ticks 200 --propfirm config/propfirm_example.yaml` | exit 0; same line |
| 7 | `TRADING_MODE=LIVE LIVE_TRADING_ENABLED=true ... --ticks 10` | **exit 1**; `RuntimeError: Live trading is not implemented. PAPER only.` (from `core/config.py:__post_init__`) |
| 8 | `run_backtest_stage10.py` | exit 0 (36.3 s); `stage10_report.json` regenerated |
| 9 | `run_backtest_stage11.py` | exit 0 (1.5 s); `stage11_report.json` regenerated |

The 0-trade synthetic runs are the honest baseline, not a failure:
the real QUANT path is untrusted on the synthetic edge (Stage 8
§14.7 — skill swings −0.10…+0.31, `trusted()` flaps), so the gate
correctly keeps the engine flat at $1000.00. Lifecycle/relay proofs
with actual trades live in the Stage 8/12 tests (injected-consensus
pattern); the gate was NOT weakened for this check. Live mode was NOT
run in this stage (operator decision — no live run, no live Telegram
session).

### 19.5 Backtest report regeneration — shadow-head flip (recorded, not hidden)

Regenerating `stage10_report.json` with the current code changed the
shadow-head section versus the committed Stage 10 report:

| Field | Committed (Stage 10) | Regenerated (Stage 13) |
|---|---|---|
| `live_skill` | +0.1142 | +0.1142 (unchanged) |
| `shadow_skill` | −0.7926 | **+0.2121** |
| `margin` | −0.9068 | **+0.0979** |
| `offset` | −4.7491 | **−0.5** |
| verdict | DO NOT PROMOTE | "shadow beats live by +0.0979 … promote — measured win on SYNTHETIC labels only; NOT promoted in production (real-data OOS confirmation required, Stage 9 §15.7)" |

Cause: the Stage 11 SafeUpdater cumulative-offset bound (±0.5).
The Stage 10 run predates the bound, so the shadow walked to
−4.7491 and lost decisively; with the bound it clamps at −0.5 and
beats live by +0.0979 on the same synthetic labels. **The bound
works as intended — and the flip is itself the evidence.** The
regenerated report is kept (it is the current code's truth; the
Stage 10 numbers stay in §16 as the historical pre-bound
measurement). Promotion policy is UNCHANGED: a synthetic-only win
promotes nothing; promotion requires real-data OOS confirmation
(Stage 9 §15.7). Do not cite the +0.0979 margin as a live edge.
`stage11_report.json` changed only in the wall-time note (1.7 s →
1.5 s). No Stage 10 test asserts the old shadow numbers (the suite
stays green on the regenerated reports).

### 19.6 Open-item decisions (Stage 13)

**FIXED (small and safe):**

1. **Close-request flag persistence** (Stage 12 deferred item).
   `ExecutionAgent.state_dict()` now carries `close_requested` and
   `_load()` restores it; `request_close_all()` saves immediately, and
   the snapshot handler saves again after clearing the flag (the
   pre-fix code saved inside `_close_position` BEFORE the flag was
   cleared, so a crash between close and clear would have re-executed
   an already-served close — harmless, now tidy). Proven by three new
   tests: flag survives a relay; position open + request + reload +
   next snapshot tick → closed via `manual_close_all` (qty 2.0, same
   ledger path as a stop exit); request with no position is a harmless
   no-op that clears itself. A second reload after a served close
   finds no pending request.
2. **Telegram audit log gitignore** (see §19.2).

**DECIDED — signed-approval scheme: NOT implemented.**
The bus is in-process and in-memory; every producer (the 13 agents
and the panel bridge) runs in the same process under the same
operator. A forged `survivor_approved: True` can only come from code
already inside that process, which could call the execution code
directly — a signature whose key lives in the same process adds key
management and zero security. The guarantee rests instead on the
structural property (only `survivor_agent.py:341` ever emits the flag
— grep-verified in this stage), the single-entry-point flag gate in
`ExecutionAgent` (forged approvals counted in `rejected_forgeries`),
and the veto tests on every approval path — sufficient for this
deployment model. **Trigger for revisiting:** if the bus ever crosses
a process or network boundary, or accepts order input from outside
the process, a signed-approval scheme becomes mandatory before that
deployment ships. Documented in `ARCHITECTURE.md` §5.

**DEFERRED (with reasons — unchanged from earlier stages):**

- Multi-day prop-firm validation: needs a multi-day backtest or real
  recordings; the synthetic run spans one event-time day.
- Real-firm rules loading: operator work (check current official
  docs, set `source`/`source_date`); no firm named as permitting
  automated trading.
- OOD swap-in in the LOSS agent: wiring exists and is tested; the
  runtime swap waits for real entries in volume.
- Trust-gate re-tune / real-data run: no live run ever made; the
  procedure is written and exercised on synthetic ticks only. The
  gate was NOT weakened. Operator/parent decision.
- Assumed 0.85 correlation; uncalibrated impact kappa (10 bps);
  queue position an approximation: all need real fills / real data.
- MEMORY linear-scan index past ~100k rows: per-tick cost grows with
  row count; an index is Stage 10 follow-up work, not a Stage 13 fix.
- Walk-forward fold instability diagnosis (Stage 10: fold 2
  near-silence, folds 2–3 negative): needs diagnosis before any
  real-data claim; fold-level stability (fraction of folds with
  PF > 1) should join the acceptance criteria.
- Perps re-test: needs a collinearity-capable learner; both Stage 10
  candidates were rejected — record, don't redo without a new
  learner idea. Perps features stay OFF by default.
- No funding timer; per-adapter → head `data_ok` mapping;
  multi-symbol support; ARBITER cannot yet request limit/TWAP
  orders (`decide_full` emits no `order_type`).
- No lockfile (see §19.3).

### 19.7 Docs delivered (Part 18)

- `predator/ARCHITECTURE.md` (new): system overview with text
  diagram, module inventory (every `core/`, `core/agents/`,
  `data/` module, one line each), agent inventory (13 agents +
  topics), decision + risk flow, persistence map, configuration
  reference (every env var + config file, PAPER-only guard), known
  limitations + honest open items.
- `predator/README.md`: fresh-clone install (venv, requirements,
  env vars), launch commands (synthetic / recorded / live-operator),
  Telegram setup (env vars only, no token in repo), prop-firm config
  usage, backtest + re-tune procedure, test-suite instructions.
  Root `README.md` v2 section updated to point at the new docs and
  the Stage 13 result.
- `predator/DEVELOPMENT_STATUS.md`: Stage 13 section, complete stage
  table (Stages 0–13), honest "what remains" list, merge-readiness
  assessment (see there — NOT merged; parent decision).
- This section (§19) in `AUDIT.md`.

### 19.8 Test evidence

New `predator/tests/test_hardening_stage13.py`: 6 tests — close-request
relay ×3 (flag survives, executes after relay, no-position no-op),
secrets scan (tree + workflows + config), `.env.example` placeholder
check, audit-log gitignore check. All 6 pass (0.48 s). Full suite:
**350 passed from the repo root AND 350 passed from inside
`predator/`** (final-run times in `DEVELOPMENT_STATUS.md`). No
regressions, no existing test touched (one existing module extended
additively: `execution_agent.py` gained the persisted close-request
field; `.gitignore` gained the audit-log line; two report JSONs
regenerated, §19.5). Final runs: **350 passed from the repo root
(199.20 s) AND 350 passed from inside `predator/` (284.27 s,
VM-throttle-inflated)**. All results synthetic where market data is
involved.
