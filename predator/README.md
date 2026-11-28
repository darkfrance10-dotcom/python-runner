# PROJECT PREDATOR - paper trading + Telegram (PAPER MODE ONLY)

## Start
1. `pip install -r requirements.txt`
2. `cp .env.example .env` -> fill the NEW (rotated) bot token + your numeric Telegram user ID (@userinfobot). Check BINANCE_* hosts work from your country.
3. `python -m engine.market_data` -> 20 s smoke test of the live feed (prints event counts per kind).
4. `python main.py` -> feed + recorder (data/raw/*.jsonl.gz) + engine + Telegram. Send /dashboard.
5. Tests: `python -m pytest -q` (25 tests, ~1 min).

## Architecture (single event path: live == replay == backtest)
engine/market_data.py (Binance WS + REST OI, reconnect, recorder, replay) -> engine/trading_engine.py (event-time loop)
intelligence/features.py (OFI, Hawkes-n, flicker, entropy, funding z, OI, liquidations) -> regime_detection.py (numpy HMM)
-> prediction_engine.py (OFI online-logit, forced-flow priors, naive baseline; prediction log; Platt w/ holdout; skill+t-test)
-> signal_engine.py (ensemble + gates + sizing) -> risk/ (veto) -> execution/paper_executor.py -> engine/portfolio.py (SQLite)
telegram_ui/ (auth, rate limit, confirmations, dashboard, notifier queue) | backtesting/ (replay, walk-forward, Monte Carlo, deflated Sharpe)

## Trust gate
A model may influence trades only after beating the naive baseline's Brier score with t >= 2 on OVERLAP-ADJUSTED independent samples
(>= 30). Expect this to take DAYS of live data, not hours. Until then the bot correctly does nothing. HMM regime needs ~2000 samples (~3 h).

## Known limits
Spot long-only (no funding payments; funding/OI are signals). Pending orders are not persisted across restart (positions are).
Priors in ForcedFlowModel are unvalidated. Synthetic data (backtesting/synthetic.py) is for plumbing tests only.
