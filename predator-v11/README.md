# PROJECT PREDATOR — V1.0 Integrated Paper Trading System

A runnable modular research and paper-trading platform for Binance USD-M perpetual public market data. **PAPER ONLY. No live order submission code exists.** The initial capital is a simulated $1,000.

## Implemented
- Async Binance USD-M Futures WebSocket consumer for aggregate trades and differential depth.
- REST depth snapshot bootstrap and local order-book sequencing using `U/u/pu`, gap invalidation and resynchronization.
- Feature extraction: signed trade flow, depth imbalance, microprice displacement, spread, realized volatility, entropy proxy, flow/price response and event-intensity proxy.
- Modular agents: RADAR, FLOW, LIQUIDITY, QUANT, PREDICTOR, MEMORY, MACRO status, EXECUTION planner, ARBITER and independent SURVIVOR risk veto.
- Paper broker with bid/ask fills, configurable fees/slippage, stops/targets, dynamic equity and position sizing.
- SQLite event, signal, trade and equity snapshots.
- Optional Telegram controller with authorization allowlist and paper-only controls.
- Streamlit dashboard.
- CSV OHLCV backtest baseline and automated tests.

## Install
Python 3.10+ (3.11/3.12 recommended):
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # Windows: copy .env.example .env
python -m predator
```
Optional dashboard in another terminal: `streamlit run dashboard.py`.
Tests: `python -m unittest discover -s tests -v`.
Backtest: `python -m predator.backtest --csv data/BTCUSDT_1m.csv --symbol BTCUSDT`.

## Telegram
Create a bot using BotFather. Put a newly generated token in `.env` and numeric authorized Telegram user IDs in `TELEGRAM_ALLOWED_USER_IDS`, comma-separated. Never paste tokens into chat or commit `.env`. Revoke any previously exposed token. Telegram is optional and its outage does not stop the market engine.

## Safety
`TRADING_MODE` must be `PAPER`; `LIVE_TRADING_ENABLED` must be false. Config validation rejects live mode. There is no exchange order placement adapter. `/closeall` closes simulated positions only.

## Important research limitations
This is a complete integrated **V1 paper-trading codebase**, not a validated profitable strategy or institutional-grade execution stack. The predictor is a transparent heuristic, not a trained/calibrated ML model. Hawkes intensity is only a proxy, not a fitted Hawkes process. Entropy and absorption are proxies, not proof of hidden liquidity. The local book is a finite-depth reconstruction, not the entire market or hidden orders. The backtester is a simplified next-bar OHLCV baseline, not tick/L2 replay; it does not model funding, queue position, realistic partial fills or intrabar path. Macro, open interest, liquidation and cross-exchange adapters are not connected. Validate on clean out-of-sample data before interpreting any performance. A 90% win rate or profitability is not guaranteed.

## Project tree
```
predator/{config,models,storage,book,features,agents,risk,execution,exchange,engine,telegram_control,backtest}.py
 dashboard.py
 tests/test_core.py
```

## Quant research primitives added in this build

`predator.research` contains a bounded maximum-likelihood fit for a stationary
univariate exponential Hawkes process (with the stability constraint
`alpha / beta < 1`), a two-sided CUSUM change detector, a rolling Brier-score /
calibration monitor, and a causal rolling regime classifier. The live feature
engine refreshes the Hawkes fit at most once every 10 seconds and exposes its
intensity and branching ratio as research features. These are diagnostics,
not evidence of predictive edge; no model is represented as trained. Hawkes
fitting returns no result until at least 30 observed trade events are present.
