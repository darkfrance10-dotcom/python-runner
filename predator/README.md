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

---

## PROJECT PREDATOR v2 — paper runtime (branch `predator-v2`, PAPER ONLY)

The v2 engine lives in `core/` + `core/agents/` with its own docs:
`DEVELOPMENT_STATUS.md` (stage log) and `AUDIT.md` (evidence). Stage 8
DONE: the integrated paper runtime with relay-proof persistence.

Launch (from `predator/`):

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

Mandatory config: `TRADING_MODE=PAPER`, `LIVE_TRADING_ENABLED=false`,
`INITIAL_CAPITAL=1000` (LIVE is refused). Full decision path every tick
(RADAR → FLOW/LIQUIDITY → QUANT/PREDICTOR multi-horizon + regime →
HUNTER → EVALUATOR → ARBITER → SURVIVOR → EXECUTION) with entries,
exits, fees, slippage, funding, partial fills, ledger, equity and
drawdown. State persists across 6 h relays under `state/predator/`
(gitignored). Tests: `python -m pytest tests/ -q` — 344 passed
(28 Nov 2026, both from the repo root and from inside `predator/`).
All market-data results so far are SYNTHETIC — no real recorded data
exists yet. The v2 runtime is NOT wired into the live chain (merge
decision after Stage 13); never touch `never-stop.yml`, `host.py` or
`predator_runner.py` for v2 work.

## Telegram control panel (Stage 12, Part 14)

```bash
# Needs TELEGRAM_BOT_TOKEN + TELEGRAM_AUTHORIZED_USER_ID in the
# environment (GitHub Secrets on the runner; never in code, tests, or logs).
python run_paper_v2.py --mode synthetic --ticks 1500 --telegram
# Prop-firm adapter (disabled by default; EXAMPLE values only, not any
# real firm's rules — check the firm's current official docs first):
python run_paper_v2.py --mode synthetic --ticks 1500 \
    --propfirm predator/config/propfirm_example.yaml --telegram
```

All 25 commands (`/start /help /status /dashboard /balance /positions
/performance /profit /history /analysis /signals /market /opportunities
/confidence /risk /drawdown /exposure /pause /resume /closeall /shutdown
/restart /report /daily /weekly`) read live runtime state; where a
source has no data yet the reply says so. Security: authorized user IDs
only, 30 commands/min/user (10/min per command), audit log at
`state/predator/telegram_audit.jsonl`, and `/closeall` / `/shutdown` /
`/restart` need a confirmation code (`/confirm CODE`, 5 min). Telegram
never bypasses SURVIVOR: `/pause` / `/resume` map to the typed
`risk.control` halt/resume, and `/closeall` halts first, then closes
through the normal execution close path. Without the env vars (or when
Telegram is down) the engine runs WITHOUT Telegram — notifications
queue with backoff and drain on reconnect. Tests: 344 passed
(28 Nov 2026, both invocations).
