"""SYNTHETIC market generator for PLUMBING/UNIT TESTS ONLY. Results on it say nothing about real markets.
edge=0 -> pure random walk (a correct system must find no skill and not trade).
edge>0 -> a hidden flow state drives both trade signs and later drift (a correct system should detect it)."""
import math
import numpy as np
from engine.events import Event


def synth_events(seconds=7200, seed=0, edge=0.0, sym="BTCUSDT", start=1.7e9, dt=0.25, vol_bps_per_s=1.5):
    rng = np.random.default_rng(seed)
    mid, s, oi, fund = 30000.0, 0.0, 1e5, 1e-4
    tick, nxt_oi, liq_left = 0.1, start, 0
    nxt_funding = (int(start // 28800) + 1) * 28800
    out = []
    for i in range(int(seconds / dt)):
        ts = start + i * dt
        s = 0.9998 * s + 0.02 * rng.standard_normal()   # ~20 min persistence, std ~1
        drift = edge * s * 1e-4 * dt                          # edge bps/sec * dt
        mid *= math.exp(vol_bps_per_s * 1e-4 * math.sqrt(dt) * rng.standard_normal() + drift)
        bid = round(mid / tick) * tick - tick / 2
        ask = bid + tick
        qb = np.exp(rng.normal(0, 0.3, 20) + 0.3 * s) * 1.0
        qa = np.exp(rng.normal(0, 0.3, 20) - 0.3 * s) * 1.0
        out.append(Event(ts, "book", sym, {"bids": [(round(bid - k * tick, 2), float(qb[k])) for k in range(20)],
                                           "asks": [(round(ask + k * tick, 2), float(qa[k])) for k in range(20)]}))
        p_buy = 1 / (1 + math.exp(-2 * s))
        for _ in range(rng.poisson(2)):
            sell = rng.random() > p_buy
            out.append(Event(ts, "trade", sym, {"p": bid if sell else ask, "q": float(rng.exponential(0.2)), "sell": bool(sell)}))
        out.append(Event(ts, "funding", sym, {"rate": fund + 1e-5 * rng.standard_normal(), "mark": mid, "next": nxt_funding}))
        if ts >= nxt_oi:
            oi *= 1 + 0.0005 * rng.standard_normal(); nxt_oi = ts + 15
            out.append(Event(ts, "oi", sym, {"oi": oi}))
        if liq_left == 0 and rng.random() < 0.0004:
            liq_left = 8
        if liq_left:
            liq_left -= 1
            out.append(Event(ts, "liq", sym, {"side": "SELL", "q": 3.0, "p": bid}))
    return out
