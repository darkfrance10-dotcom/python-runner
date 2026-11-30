# PROJECT PREDATOR v2.0 — PAPER-trading quantitative research platform

**PAPER ONLY.** Real public market data, simulated fills. Live trading is not implemented and is blocked by a safety lock
(`TRADING_MODE=PAPER`, `LIVE_TRADING_ENABLED=False`; any other value aborts startup). **Nothing in this repository is evidence of
live profitability.** See `docs/LIMITATIONS.md` before trusting any number.

## Install
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # edit: Telegram token/user IDs (optional)
python -m predator initdb
python -m predator check-config
```
## Run
```bash
python -m predator run                       # live PAPER: Binance+Bybit+OKX public feeds -> engine -> state.json + SQLite
python -m predator run --supervise           # auto-restart on /restart (exit code 75)
python -m predator collect data/raw.jsonl.gz # only record raw normalized market data (for later research/backtests)
streamlit run predator/ui/dashboard.py       # dashboard (reads data/state.json + data/predator.db; no demo data)
```
## Telegram
1. Create a **new** bot token with @BotFather (the old exposed one is compromised). 2. Put it in `.env` as `TELEGRAM_BOT_TOKEN` and your numeric user ID in `TELEGRAM_ALLOWED_USER_IDS`.
3. `/help` lists commands. `/closeall`, `/shutdown`, `/restart` need `/confirm <code>` within 30 s. Unauthorized users are ignored and audited.
The engine keeps running if Telegram is unreachable.
## Backtesting / research
```bash
python -m predator backtest --file data/raw.jsonl.gz --hours 24     # recorded data (train 50% / validation 20% / OOS 30%)
python -m predator backtest --hours 6 --edge 0.5 --symbols BTCUSDT  # SYNTHETIC planted-edge pipeline validation (not market evidence)
python -m predator research --hours 4 [--null]                      # hypotheses H1-H5; --null = false-discovery control
python -m predator selftest                                         # full test suite
python -m predator verify-audit data/survivor_audit.jsonl           # hash-chain integrity of the SURVIVOR audit log
python -m predator propfirm --rules config/presets/generic_evaluation_template.json
```
Docs: `docs/ARCHITECTURE.md`, `AGENTS.md`, `MATH.md`, `RESEARCH.md`, `TESTING.md`, `LIMITATIONS.md`.

## Status
See `docs/LIMITATIONS.md` (implemented / tested / experimental / unavailable) and `docs/TESTING.md` (actual results).
