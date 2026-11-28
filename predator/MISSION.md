# PROJECT PREDATOR — MASTER DEVELOPMENT MISSION

Source: mission brief received from Zod, 28 Nov 2026 (chat « Trouver un VPS gratuit sur GitHub »).
Branch: `predator-v2`. The live v1 stays on `main` and keeps running — v2 merges only when tested.

## Philosophy

PREDATOR DOES NOT CHASE THE MARKET. IT HUNTS FOR INEFFICIENCIES.
- Ambitious research objective: 90% win rate — never claim it is guaranteed; demonstrate through rigorous testing.
- Maximize net expectancy. Discover opportunities across multiple horizons. Detect moves early. Minimize false signals. Adapt to regime change. Control losses. Learn from failed predictions. Exploit measurable statistical advantages.
- No artificial cap on trades/day. Prefer 10 excellent opportunities over 100 mediocre signals, but no unnecessary restrictions.
- A high win rate with catastrophic losses is unacceptable.

## Part 2 — Audit first

Full audit of the supplied prototype before new functionality: weak algorithms, oversimplified models, inefficient calculations, architectural limits, missing validations, data leakage, memory, bottlenecks, error handling, weak simulation assumptions, missing research capabilities. Replace weak code, don't preserve it. Document architectural and mathematical decisions.

## Part 3 — LPI: Latent Pressure Intelligence (original engine)

Infer latent pressure from observable behavior — interactions, not isolated signals: aggressive buy/sell, book depth, adds/cancels, liquidity absorption, price response to aggressive volume, market-impact changes, open interest, funding, liquidations, spot/perp divergence, cross-exchange spreads, volatility transitions, transaction intensity.
Example interaction: strong aggressive buying + weak upward price move + persistent sell replenishment + unusual cancellations = a different state than any single signal.
Research + experimentally implement: Hawkes/multivariate point processes, DeepLOB and order-book nets, Bayesian online learning, HMMs, online change-point detection, information theory/entropy, optimal transport, microstructure models, extreme value theory, meta-labeling, statistical arbitrage, anomaly detection, optimal execution, TCNs, transformers, ensembles, probabilistic forecasting, regime switching, cross-asset lead-lag, online adaptive models — and beyond. Benchmark everything; a complex net is not automatically better than a simple statistical model.
Original algorithms: for each — hypothesis, inputs, formulation, implementation, comparison vs existing, out-of-sample test, incremental contribution, keep/reject on evidence. No impressive names for ordinary formulas.

## Part 4 — Multi-agent architecture (quant modules, NOT eleven LLM conversations)

RADAR (monitor all markets), HUNTER (opportunity discovery), FLOW (aggressive flow), LIQUIDITY (book structure/depth/replenishment/cancels/concentrations), QUANT (math/stats), MACRO (events/external context), MEMORY (historical configs, pattern retrieval, outcome analysis), PREDICTOR (probabilistic multi-horizon forecasts), EXECUTION (entry/exit optimization), ARBITER (central decision), SURVIVOR (independent risk control, absolute veto). Additional agents only with measurable benefit. Specialized quantitative modules, async computation, structured messages, clear interfaces. Parallel analysis without unnecessary delays.

## Part 5 — Opportunity discovery

Types: liquidity imbalances, absorption, aggressive-flow acceleration, liquidation cascades, unusual OI changes, funding dislocations, spot/perp divergences, cross-exchange inefficiencies, volatility transitions, book anomalies, statistical deviations, momentum exhaustion, short-term dislocations, emerging regime changes.
Evaluation layer per opportunity: directional probability, expected return, expected adverse/favorable excursion, time to target, invalidation probability, execution costs, risk/reward, model uncertainty. High model score ≠ high probability of success. Calibrate probabilities on real historical outcomes.

## Part 6 — Market data infrastructure

Instruments: BTCUSDT, ETHUSDT, SOLUSDT. Market type: USDT perpetual futures.
Exchanges: Binance, Bybit, OKX (public market-data interfaces). Exchange-independent data layer.
Collect: individual trades, L2 book updates, best bid/ask, snapshots, funding rates, open interest, liquidation events where available, mark/index prices, historical candles, spot observations.
Implement: async WebSockets, auto-reconnect, heartbeat monitoring, sequence validation, timestamp sync, duplicate/missing-event detection, data integrity monitoring, raw event persistence, deterministic replay. Never silently fabricate missing observations. Store raw data for independent re-testing.

## Part 7 — Prediction engine

Multi-horizon (very short, short, intraday, multi-hour). Each prediction: direction, probability, confidence interval, expected move, horizon, invalidating conditions, supporting evidence, model disagreement, uncertainty. Probability calibration + continuous monitoring of prediction quality. No false precision.

## Part 8 — ARBITER and SURVIVOR

ARBITER decides BUY / SELL / WAIT / REJECT from: predictions, opportunity quality, expected net profitability, execution feasibility, regime, uncertainty, portfolio exposure.
SURVIVOR independently enforces: position sizing, max risk/trade, daily loss limits, overall drawdown limits, exposure limits, correlation exposure, leverage restrictions, emergency halt. SURVIVOR is never bypassed by ARBITER or any agent.

## Part 9 — Advanced execution engine

Realistic simulation: market/limit orders, aggressive/passive, spread costs, slippage, queue priority, partial fills, liquidity constraints, market impact, latency, funding payments. Optimal execution algorithms. No fill just because a signal fired. No future information in fill simulation.

## Part 10 — Paper trading (mandatory initial config)

TRADING_MODE=PAPER, LIVE_TRADING_ENABLED=False, INITIAL_CAPITAL=1000. No live order-placement functionality activated. Simulate entries, exits, fees, slippage, funding, partial fills, position management, realized/unrealized P&L, equity, drawdown. Complete trade ledger.

## Part 11 — Learning from losses

After every losing trade: which prediction failed, which assumptions were wrong, which signals misled, regime change, execution quality, overconfidence, misclassification. Error-analysis + model-monitoring framework. Careful online learning; prevent overfitting and catastrophic drift. Never auto-increase size to recover losses. Distinguish bad prediction vs bad execution vs statistically normal loss.

## Part 12 — Advanced backtesting

Mandatory: historical replay, event-driven backtesting, walk-forward validation, out-of-sample evaluation, Monte Carlo, ablation studies, parameter sensitivity, transaction-cost modeling, data-leakage detection, lookahead-bias prevention, survivorship-bias prevention, regime-specific performance.
Track: win rate, profit factor, net expectancy, avg winner/loser, max drawdown, Sharpe, Sortino, fees, slippage, turnover, exposure, calibration, false-positive rate, opportunity capture rate. The 90% win-rate objective is investigated, not forced through artificial assumptions.

## Part 13 — Prop-firm compatibility

Configurable risk-rules adapter: daily drawdown, max overall drawdown, static/trailing drawdown, profit targets, max leverage, position limits, minimum trading days, news/weekend restrictions, consistency requirements. Never assume a firm permits automated trading; rules configurable after checking the firm's current official documentation.

## Part 14 — Telegram control panel

Bot: @ompredatorbot. Commands: /start /help /status /dashboard /balance /positions /performance /profit /history /analysis /signals /market /opportunities /confidence /risk /drawdown /exposure /pause /resume /closeall /shutdown /restart /report /daily /weekly.
Real-time notifications: new opportunities, simulated entries/exits, stop-loss/target events, risk warnings, market anomalies, system errors, daily reports. Dashboard shows actual system data.
Security: authorized user IDs, secrets in env vars, no hardcoded credentials, audit logs, command rate limiting, confirmation for dangerous operations. Telegram must never bypass SURVIVOR. Telegram disconnection must not stop the trading engine.

## Part 15 — Software engineering

Python. Clean modular maintainable code. Asyncio where appropriate, typed interfaces, structured logging, configuration management, persistent storage, automated tests, error recovery, monitoring, documentation. Database per actual requirements. Practical low-cost architecture, scalable. Avoid unnecessary dependencies. Optimize only where benchmarks show a bottleneck. Reliability over theoretical speed.

## Part 16 — Continuous improvement

Authorized to improve beyond the original design. Challenge the prototype's assumptions and your own. Search academic literature and technical docs when needed. Prioritize methods with reproducible evidence.

## Part 17 — Development execution

Build, don't roadmap. For each stage: implement, test, fix, document, integrate, report what is genuinely complete, identify what remains. Continue until the complete integrated PAPER system is implemented. If a limitation appears, find an alternative — don't abandon the feature. Never fabricate successful tests or performance results. On context/session limit: save exact project state, update DEVELOPMENT_STATUS.md, provide precise continuation instructions. Never restart from scratch unnecessarily.

## Part 18 — Final deliverable

Complete Python source, all agents, original + improved quant models, market-data adapters, persistent storage, historical replay, prediction engine, ARBITER, SURVIVOR, paper execution engine, backtesting framework, performance analytics, Telegram integration, automated tests, configuration templates, installation instructions, technical documentation, development status, architecture documentation. Clear command to launch the complete system in PAPER mode. App must start safely even if some optional data sources are unavailable.

---

## Hard constraints from the real infrastructure (measured 28 Nov 2026 — non-negotiable)

1. **Live v1 is running on `main`** (never-stop chain, GitHub Actions, repo `darkfrance10-dotcom/python-runner`). Do NOT touch `main`, `never-stop.yml`, `host.py`, `predator_runner.py`, or `predator/` on main. All v2 work happens on branch `predator-v2` and merges only after tests pass.
2. **PAPER only.** `TRADING_MODE=PAPER`, `LIVE_TRADING_ENABLED=false`. No live order-placement code path anywhere. Any `LiveTradingForbidden`-style guard stays.
3. **Binance.com is geo-blocked (HTTP 451) from GitHub Actions US runners** — REST, WS and fapi. Spot works via Binance Vision (`wss://data-stream.binance.vision/stream`, public). Perps data (funding, OI, liquidations, mark price) is DEAD on Actions via binance.com. **Probe Bybit and OKX public WS/REST reachability from a runner before designing the perps data layer**; design for graceful degradation (system starts safely with sources missing). The full perps bot may need a non-US VPS — say so explicitly if the probe proves it.
4. **6-hour run cap, in-memory state resets at every relay.** Learned state (model weights, skill pairs, regime buffers) MUST be persisted to disk (`state/predator/`, SQLite/files, committed back) or the system can never accumulate skill. Positions/capital already survive via `paper.db`.
5. **Compute budget:** Actions runners 4 vCPU / 16 GB, 6 h max per run; this VM 1.5 CPU / 6 GB. No heavy transformer/DeepLOB training here — online statistical models first; neural nets only if benchmarks justify AND they fit the budget.
6. **Tests must pass** (`pytest`, suite in `predator/tests/`). Never fabricate test or performance results. No secrets in code or repo — env vars / GitHub Secrets only.
7. **Telegram contract:** existing commands + the new Part 14 list; auth by authorized user ID; dangerous commands need confirmation; Telegram outage must never stop the engine.
