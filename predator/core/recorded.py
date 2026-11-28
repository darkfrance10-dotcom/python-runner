"""Run the core over REAL recorded events (Stage 2 wiring to Stage 1).

Reads a raw JSONL recording with the Stage 1 deterministic replay
(``data.replay.replay_files`` — exactly the recorded events, in order),
converts them to per-second core Ticks with ``LiveFeed``, and runs one
``backtest.run`` per symbol with its own LPI instance (per-symbol
normalization: no state is shared across symbols).

No recorded data exists yet (the first v2 runtime that records is Stage 8,
or a standalone ``DataLayer`` recording run) — this module is exercised in
tests on a synthetic JSONL recording built from typed events, and the
numbers it produces on synthetic data are labeled synthetic.
"""
from data.replay import replay_files

from .backtest import run
from .config import Config
from .live_feed import LiveFeed
from .lpi import LPI


def run_recorded(paths, cfg=None, symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT"),
                 tp_bps=40.0, sl_bps=25.0, **run_kw):
    """Run the core over recorded JSONL files. Returns {symbol: report}."""
    cfg = cfg or Config()
    feed = LiveFeed(symbols)
    ticks_by_sym = {s: [] for s in feed.symbols}
    last_ts = 0.0
    for ev in replay_files(paths):
        last_ts = max(last_ts, ev.ts)
        for sym, tick in feed.on_event(ev):
            ticks_by_sym[sym].append(tick)
    for sym, tick in feed.flush(last_ts + 1):
        ticks_by_sym[sym].append(tick)
    reports = {}
    for sym in feed.symbols:
        ticks = sorted(ticks_by_sym[sym], key=lambda t: t.ts)
        if not ticks:
            continue
        lpi = LPI(cfg.horizon)
        reports[sym] = run(ticks, cfg, lpi, tp_bps=tp_bps, sl_bps=sl_bps,
                           **run_kw)
        reports[sym]["n_ticks"] = len(ticks)
        reports[sym]["n_learned"] = lpi.n_learned
        reports[sym]["warmed_up"] = lpi.warmed_up
    reports["_feed"] = feed.stats()
    return reports
