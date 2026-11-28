"""PROJECT PREDATOR v2 — paper trading runtime (Part 10, Stage 8).

One clear launch command, three modes (PAPER ONLY — the config guard in
``core/paper_runtime.py`` refuses any LIVE configuration):

    # Synthetic ticks (deterministic demo / smoke test):
    python run_paper_v2.py --mode synthetic --ticks 2000

    # Deterministic replay of a Stage 1 JSONL recording:
    python run_paper_v2.py --mode recorded --recording state/predator/raw/20261128.jsonl

    # Live feeds (OKX perps primary, Bybit WS secondary, Binance Vision
    # spot anchor; starts safely with any subset of feeds, incl. zero).
    # Records raw events to state/predator/raw/ for Stage 10:
    python run_paper_v2.py --mode live

Run from the repo root (``python predator/run_paper_v2.py ...``) or from
inside ``predator/`` (``python run_paper_v2.py ...``). State lives under
``state/predator/`` (``state.db`` + ``memory.db`` + ``raw/``) and survives
6 h relay restarts: re-running the same command resumes positions,
working orders, ledger, budgets, halt state and learned state.

Environment (mandatory Part 10 config — defaults shown):
    TRADING_MODE=PAPER  LIVE_TRADING_ENABLED=false  INITIAL_CAPITAL=1000
Anything else raises at startup. No live order-placement code exists.

Stage 12 options:
    --propfirm predator/config/propfirm_example.yaml
        Enable the prop-firm adapter AFTER SURVIVOR (disabled by
        default; the example file carries EXAMPLE values only, not any
        real firm's rules — check the firm's current official docs).
    --telegram
        Attach the v2 Telegram control panel (Part 14). Needs
        TELEGRAM_BOT_TOKEN + TELEGRAM_AUTHORIZED_USER_ID in the
        environment; when either is absent the engine runs WITHOUT
        Telegram (a warning is logged) and a Telegram outage never
        stops the engine — notifications queue with backoff.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.agents.telegram_panel import (  # noqa: E402
    HttpPollingTransport, PanelEventBridge, PanelNotifier,
    build_panel_from_env, run_panel)
from core.paper_runtime import PaperRuntime, config_from_env  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def main() -> None:
    ap = argparse.ArgumentParser(description="PROJECT PREDATOR v2 — paper runtime")
    ap.add_argument("--mode", choices=("synthetic", "recorded", "live"),
                    default="synthetic")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--state-dir", default=None,
                    help="state directory (default: state/predator/)")
    ap.add_argument("--seed", type=int, default=1,
                    help="synthetic mode: generator seed")
    ap.add_argument("--ticks", type=int, default=2000,
                    help="synthetic mode: ticks to RUN (after --skip); "
                         "live/recorded mode: max ticks to run (0 = unlimited)")
    ap.add_argument("--skip", type=int, default=0,
                    help="synthetic mode: ticks to skip (relay continuation)")
    ap.add_argument("--recording", action="append", default=[],
                    help="recorded mode: JSONL recording path (repeatable)")
    ap.add_argument("--warmup-labels", type=int, default=500)
    ap.add_argument("--save-every-ticks", type=int, default=500)
    ap.add_argument("--propfirm", default=None,
                    help="prop-firm rules config (.yaml/.json) — adapter "
                         "enabled AFTER SURVIVOR; disabled by default")
    ap.add_argument("--telegram", action="store_true",
                    help="attach the v2 Telegram control panel (needs "
                         "TELEGRAM_BOT_TOKEN + TELEGRAM_AUTHORIZED_USER_ID; "
                         "engine runs without Telegram when absent)")
    args = ap.parse_args()

    cfg = config_from_env()  # raises RuntimeError on any LIVE config
    max_ticks = args.ticks if args.ticks > 0 else None
    rt = PaperRuntime(mode=args.mode, state_dir=args.state_dir,
                      symbol=args.symbol, cfg=cfg,
                      synthetic_seed=args.seed, synthetic_n=args.ticks,
                      synthetic_skip=args.skip,
                      recording_paths=args.recording,
                      save_every_ticks=args.save_every_ticks,
                      warmup_labels=args.warmup_labels,
                      propfirm_config=args.propfirm)
    print(f"PAPER runtime starting: mode={args.mode} symbol={args.symbol} "
          f"capital={cfg.initial_capital} state_dir={rt.state_dir} "
          f"run_id={rt.run_id} "
          f"propfirm={'on' if rt.propfirm is not None else 'off'}",
          flush=True)
    try:
        if args.telegram:
            report = asyncio.run(_run_with_telegram(rt, max_ticks))
        else:
            report = asyncio.run(rt.run(max_ticks=max_ticks))
    except KeyboardInterrupt:
        print("interrupted — state saved, resume with the same command",
              flush=True)
        return
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("fills", "ledger")}, indent=2))
    print(f"trades={report['n_trades']} fills={report['n_fills']} "
          f"equity={report['equity']} drawdown={report['drawdown']} "
          f"halted={report['halted']}", flush=True)


async def _run_with_telegram(rt, max_ticks):
    """Run the engine + the Telegram panel as independent tasks.

    The panel is isolated: a Telegram outage (or a missing token)
    never stops the engine — ``build_panel_from_env`` returns None
    and the engine runs alone; a live panel failure is contained in
    its own task (run_panel never raises into the engine)."""
    panel = build_panel_from_env(rt, state_dir=str(rt.state_dir))
    if panel is None:
        print("telegram: not configured — running WITHOUT Telegram",
              flush=True)
        return await rt.run(max_ticks=max_ticks)
    notifier = panel.notifier
    bridge = PanelEventBridge(notifier)
    bridge.attach(rt.bus)
    transport = HttpPollingTransport(
        os.environ["TELEGRAM_BOT_TOKEN"])
    stop = asyncio.Event()
    engine_task = asyncio.create_task(rt.run(max_ticks=max_ticks))
    panel_task = asyncio.create_task(run_panel(panel, transport, stop))
    bridge_task = asyncio.create_task(bridge.run(stop))
    try:
        report = await engine_task
    finally:
        stop.set()
        for task in (panel_task, bridge_task):
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
    return report


if __name__ == "__main__":
    main()
