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
`ARCHITECTURE.md` (system overview, module + agent inventory, security
model, persistence map, config reference, honest limitations),
`DEVELOPMENT_STATUS.md` (stage log) and `AUDIT.md` (evidence).
Stage 13 DONE: hardening + docs. **350 tests green** (fresh venv,
both from the repo root and from inside `predator/` — see below).
All market-data results so far are SYNTHETIC — no real recorded data
exists yet, no live run has ever been made. The v2 runtime is NOT
wired into the live chain (merge decision after Stage 13); never touch
`never-stop.yml`, `host.py` or `predator_runner.py` for v2 work.

### Fresh-clone install

```bash
git clone <repo> && cd <repo>
git checkout predator-v2
python3 -m venv ~/pred-stage13-venv        # any path; do NOT reuse /tmp (resets)
~/pred-stage13-venv/bin/pip install -r predator/requirements.txt
```

Requirements: `python-telegram-bot>=21` (v1 `telegram_ui/` only — the
v2 panel is stdlib-only), `python-dotenv>=1.0` (v1 config), `pytest>=8`,
`numpy>=1.26`, `websockets>=12`, `aiohttp>=3.9`, `pytest-asyncio>=0.23`.
All are used; all are `>=` minimums with no lockfile (known
reproducibility risk — see `ARCHITECTURE.md` §9). Resolved in the
Stage 13 fresh venv: pytest 9.2.0, numpy 2.5.5, python-telegram-bot
22.8, python-dotenv 1.2.4, websockets 17.4, aiohttp 3.14.5,
pytest-asyncio 1.5.0.

### Environment variables

```bash
export TRADING_MODE=PAPER            # mandatory; anything else refuses to start
export LIVE_TRADING_ENABLED=false    # mandatory; anything truthy refuses to start
export INITIAL_CAPITAL=1000          # simulated starting capital (USD)
# Telegram panel only (env only, never in code or files):
export TELEGRAM_BOT_TOKEN=<token from @BotFather>
export TELEGRAM_AUTHORIZED_USER_ID=<your numeric id, via @userinfobot>
```

`cp .env.example .env` also works for the v1 config (placeholders
only; `.env` is gitignored — never commit it). With no Telegram env
vars the engine runs WITHOUT Telegram; with no authorized user id,
nobody is authorized (fail closed).

### Launch (from `predator/`)

```bash
# Synthetic (tests / demos) — 1500 ticks, state in state/predator/
python run_paper_v2.py --mode synthetic --ticks 1500
# Relay continuation: first 86 ticks, then 44 more on the same state dir
python run_paper_v2.py --mode synthetic --ticks 86 --state-dir state/predator/
python run_paper_v2.py --mode synthetic --ticks 44 --skip 86 --state-dir state/predator/
# Recorded replay (deterministic; same recording => same ledger, twice)
python run_paper_v2.py --mode recorded --recording rec.jsonl
# Live feed (OPERATOR ONLY — real adapters, records raw events to state/predator/raw/)
python run_paper_v2.py --mode live
# + Telegram panel (needs the two env vars above)
python run_paper_v2.py --mode synthetic --ticks 1500 --telegram
# + prop-firm adapter (disabled by default; EXAMPLE values only, not any
# real firm's rules — check the firm's current official docs first)
python run_paper_v2.py --mode synthetic --ticks 1500 \
    --propfirm config/propfirm_example.yaml
```

Mandatory config: `TRADING_MODE=PAPER`, `LIVE_TRADING_ENABLED=false`,
`INITIAL_CAPITAL=1000` (LIVE is refused — `TRADING_MODE=LIVE` exits 1
with `RuntimeError: Live trading is not implemented. PAPER only.`).
Full decision path every tick (RADAR → FLOW/LIQUIDITY → QUANT/PREDICTOR
multi-horizon + regime → HUNTER → EVALUATOR → ARBITER → SURVIVOR →
[PropFirm] → EXECUTION) with entries, exits, fees, slippage, funding,
partial fills, ledger, equity and drawdown. State persists across 6 h
relays under `state/predator/` (gitignored). Note the honest baseline:
on the synthetic edge the real QUANT path essentially never trades
(the trust gate is untrusted — that is the gate working, not a bug),
so a clean synthetic run reports `trades=0 fills=0 equity=1000.0`;
lifecycle tests use the injected-consensus pattern.

### Telegram setup

1. Create the bot with @BotFather, get the token; get your numeric id
   from @userinfobot.
2. Set `TELEGRAM_BOT_TOKEN` + `TELEGRAM_AUTHORIZED_USER_ID` in the
   environment (GitHub Secrets on the runner, env vars locally).
   Never in code, tests, logs, or the repo.
3. Launch with `--telegram`. All 25 commands (`/start /help /status
   /dashboard /balance /positions /performance /profit /history
   /analysis /signals /market /opportunities /confidence /risk
   /drawdown /exposure /pause /resume /closeall /shutdown /restart
   /report /daily /weekly`) read live runtime state; where a source
   has no data yet the reply says so. Security: authorized user IDs
   only, 30 commands/min/user (10/min per command), audit log at
   `state/predator/telegram_audit.jsonl` (gitignored), and `/closeall`
   / `/shutdown` / `/restart` need a confirmation code (`/confirm
   CODE`, 5 min). Telegram never bypasses SURVIVOR: `/pause` / `/resume`
   map to the typed `risk.control` halt/resume, and `/closeall` halts
   first, then closes through the normal execution close path. Without
   the env vars (or when Telegram is down) the engine runs WITHOUT
   Telegram — notifications queue with backoff and drain on reconnect.
   No live Telegram session has ever been run yet (first real run is
   operator work).

### Prop-firm config usage

```bash
# Copy the template, edit the values, record the source:
cp config/propfirm_example.yaml config/my-firm.yaml
# then launch with --propfirm config/my-firm.yaml
```

The adapter sits AFTER SURVIVOR: an order is approved only when BOTH
approve. It never sizes, places, or closes an order. The template
carries EXAMPLE values only — no real firm's rules were researched or
claimed. Before loading a real firm's rules, check the firm's current
official documentation and set `source` / `source_date` in the config.
Validate any config against the backtest first:
`python run_backtest_stage11.py` (see below).

### Backtest + re-tune procedure

```bash
# Stage 10 framework: walk-forward, OOS, Monte Carlo, ablation,
# sensitivity, leakage guards, shadow head — regenerates stage10_report.json (~40 s)
python run_backtest_stage10.py
# Stage 11 prop-firm validation — regenerates stage11_report.json (~2 s)
python run_backtest_stage11.py
# Trust-gate re-tune (ONLY after a real live run has produced recordings):
#   1. cd predator && python run_paper_v2.py --mode live   (operator run)
#   2. python run_backtest_stage10.py --retune-only
# The gate was NOT re-tuned on synthetic data and must NOT be weakened
# to make tests pass. All current reports are SYNTHETIC.
```

### Test suite

```bash
# from the repo root (both invocations must be green):
python -m pytest predator/tests/ -q
# from inside predator/:
python -m pytest tests/ -q
```

Stage 13: **350 tests green** from both invocations in a fresh venv
built from `requirements.txt` (pytest 9.2.0). The harness is
cwd-independent and proxy-proof. No live network in unit tests.
