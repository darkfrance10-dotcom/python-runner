"""Backtest runner: replays an event iterable through the SAME engine used for paper trading.

Segments: [(start, end, 'train'|'validation'|'oos')]. Trading is disabled in 'train' (models learn only); results
are reported per segment. Parameters may be tuned on 'validation' only; 'oos' is evaluated with frozen parameters.
"""
from __future__ import annotations
import time
import numpy as np
from ..config import Config
from ..engine import PredatorEngine
from ..memory.store import Store
from .metrics import trade_metrics, calibration_report


def run_events(cfg: Config, events, segments=None, disabled_groups=(), cost_mult=1.0, collect_calibration=True, engine_kw=None):
    if cost_mult != 1.0: cfg = cfg.with_(maker_fee=cfg.maker_fee * cost_mult, taker_fee=cfg.taker_fee * cost_mult)
    eng = PredatorEngine(cfg, Store(":memory:"), disabled_groups=disabled_groups, segments=segments, survivor_audit_path="", **(engine_kw or {}))
    cal = []
    if collect_calibration:
        def hook(s, pd, y, age):
            if pd["pred"] is not None and pd["pred"].version > 0: cal.append((pd["pred"].probs.copy(), y, pd["ts"]))
        eng.label_hooks.append(hook)
    t0 = time.time(); first = None; last = None
    for ev in events:
        if first is None: first = ev["ts"]
        last = ev["ts"]; eng.on_event(ev)
    eng.wall_s = time.time() - t0; eng.first_ts = first; eng.last_ts_seen = last; eng.cal = cal
    return eng


def report(eng, segments):
    out = {"wall_s": round(eng.wall_s, 1), "events": eng.n_events, "segments": {}}
    for a, b, name in segments:
        tr = [t for t in eng.trade_log if a <= t["closed_ts"] < b]
        ec = [(t, e) for t, e in eng.equity_curve if a <= t < b]
        m = trade_metrics(tr, ec, eng.cfg.initial_capital, duration_s=b - a)
        cal = [(p, y) for p, y, ts in eng.cal if a <= ts < b]
        m["calibration"] = calibration_report(cal)
        m["segment"] = name; m["start"] = a; m["end"] = b
        out["segments"][name] = m
    out["tiers"] = dict(eng.hunter.counts); out["survivor"] = eng.survivor.snapshot()
    out["models"] = {k: v for k, v in list(eng.snapshot()["models"].items())}
    return out
