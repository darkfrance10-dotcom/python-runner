# PROJECT PREDATOR — DEVELOPMENT STATUS

Branch: `predator-v2` (base: `e8160e1`, main at mission start). Live v1 untouched on `main`.
Mission file: `predator/MISSION.md` (18 parts + hard infra constraints).
Last update: 28 Nov 2026 ~15:30 CET — mission received, coordinator spawned.

## Stage 0 — Audit (Part 2) — IN PROGRESS
- Full audit of the v1 prototype (`predator/`): weak algorithms, models, leaks, bottlenecks, error handling, simulation assumptions.
- Deliverable: audit report + architecture plan for v2 in this file, then build stages proceed.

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
