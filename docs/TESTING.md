# Testing
```bash
python -m pytest -q          # or: python -m predator selftest
```
Last run in the build sandbox (Python 3.12): **60 passed in ~27 s** (book sequencing, adapters vs documented message formats, local fake-websocket reconnect test,
queue-model fills/fees/funding/margin, Hawkes/HMM/CUSUM recovery, forecaster learning + champion gating, SURVIVOR limits + audit tamper detection, memory store,
prop-firm rules, Telegram (fake transport), deterministic replay, lookahead (truncation invariance), segmented backtest, metrics, Monte Carlo, research framework).
Not covered by automated tests: real exchange connectivity, real Telegram API, Streamlit rendering, multi-day live soak.

## Validation experiments run (synthetic planted-effect market; seed 11, BTCUSDT, 6 h)
| Scenario | Outcome |
|---|---|
| no planted edge | no champion, 0 trades, equity 1000.00 |
| edge 0.25 | no champion (insufficient evidence), 0 trades |
| edge 0.5 | champion v1 (t=2.03); 17 trades, 76% wins, net +$0.98 after $9.41 fees, PF 1.12 |
| segmented backtest (train/val/OOS) | OOS: 13 trades, 77% wins, +$1.61, PF 1.26; sign-flip p=0.36 (NOT significant); MC P(loss)=34% |
| fees x0.5 / x2 | OOS 25 trades +$4.33 / 2 trades +$1.42 |
| flow group ablated | OOS 8 trades +$3.76 (difference vs baseline is within noise) |
| latency 500 ms | OOS 10 trades +$9.52, 100% wins — **counter-intuitive (better than 150 ms); unexplained, treat as noise or a simulator artifact; investigate before trusting any latency conclusion** |
Annualized Sharpe/Sortino in reports are meaningless at these sample sizes.
