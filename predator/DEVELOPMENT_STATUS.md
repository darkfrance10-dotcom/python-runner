# PROJECT PREDATOR — DEVELOPMENT STATUS

Branch: `predator-v2` (base: `e8160e1`, main at mission start). Live v1 untouched on `main`.
Mission file: `predator/MISSION.md` (18 parts + hard infra constraints).
Last update: 28 Nov 2026 ~15:45 CET — Stage 0 DONE (audit + architecture plan, `predator/AUDIT.md`).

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

## Stages (in order — each: implement, test, fix, document, integrate, report)

1. **Data layer (Part 6)** — exchange-independent adapters: Binance (Vision spot OK; binance.com 451 from US runners — probe first), Bybit, OKX; WS reconnect, sequence validation, raw persistence, deterministic replay. Probe perps reachability from a runner BEFORE designing around it.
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
