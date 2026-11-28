# PROJECT PREDATOR - Development status (Stage 1)

Run: `pip install pytest && python -m pytest -q && python run_paper.py`
Mode: PAPER only. Config refuses LIVE (tested). No order-placement code exists.

## Genuinely complete (7 tests pass)
- Config guard (PAPER, LIVE_TRADING_ENABLED=False, 1000 capital)
- Tick/book types, deterministic SYNTHETIC replay
- LPI v0: flow z-score, price response z-score, book imbalance, "flow not explained by price";
  online logistic model trained only on matured labels (no-lookahead test passes)
- Paper execution: book-walking fills on the execution tick (latency), partial fills, taker fees, ledger
- SURVIVOR: risk-per-trade, leverage cap, daily loss, latched max-drawdown halt
- ARBITER v0: BUY/SELL/WAIT from net edge in bps
- Event-driven backtest + metrics (win rate, PF, expectancy, MDD, Sharpe, fees)

## Caveats (do not skip)
- All results are on SYNTHETIC data with a planted flow->price signal. The 75% win rate in
  run_paper.py's test run is an artifact of that and says NOTHING about real markets.
  Net PnL there is inflated by compounding at 3x leverage on a planted edge.
- Training run produced only 5 trades (model starts at p=0.5, lr small); needs warm-up logic.
- No probability calibration yet (raw logit output used as p).
- No funding, queue position, limit orders, market impact on own orders beyond book walk.

## NOT built yet
Exchange WebSocket adapters (Binance/Bybit/OKX), raw persistence, sequence/integrity checks,
Hawkes, HMM, change-point, entropy, OT, EVT, DeepLOB/TCN/Transformer, meta-labeling, MEMORY/MACRO agents,
calibration (isotonic) + monitoring, loss-analysis framework, walk-forward + Monte Carlo + ablations,
prop-firm adapter, Telegram panel (@ompredatorbot, token via TELEGRAM_BOT_TOKEN, allowlist), async orchestration.

## Next stage
1. Data layer + raw storage + replay from real Binance public data (needs network egress; sandbox blocks it).
2. Calibration + walk-forward harness + ablation of each LPI feature.
3. Telegram panel on top of SURVIVOR.
