"""Deterministic SYNTHETIC tick generator. Flow leads price via a hidden
pressure process. Results on it prove only that plumbing works, nothing
about real markets."""
import random
from .types import Tick

def synthetic(seed: int, n: int, start=100.0, signal=0.0004):
    r = random.Random(seed)
    p, mid = 0.0, start
    for ts in range(n):
        p = 0.97 * p + r.gauss(0, 0.25)
        flow = p + r.gauss(0, 1.0)
        mid *= 1 + signal * p + r.gauss(0, 0.0003)
        base = 5.0
        bv = max(0.0, base + 2 * flow + r.gauss(0, 1)); sv = max(0.0, base - 2 * flow + r.gauss(0, 1))
        sp = 0.01
        bids = tuple((mid - sp / 2 - i * sp, 2 + abs(r.gauss(0, 1)) * 3) for i in range(5))
        asks = tuple((mid + sp / 2 + i * sp, 2 + abs(r.gauss(0, 1)) * 3) for i in range(5))
        yield Tick(ts, bids, asks, bv, sv)


def synthetic_with_perps(seed: int, n: int, start=100.0, signal=0.0004,
                         perps_signal=0.0004):
    """Like ``synthetic`` but also yields a perps dict per tick.

    The SAME hidden pressure process ``p`` that drives the flow->price edge
    also drives the perps observables, so the perps features are predictive
    of the future price move (and the control ``perps_signal=0`` makes them
    pure noise): funding = base + k*p + noise, OI drifts with p, long
    liquidations spike when p is very negative (forced selling), and the
    mark/spot divergence is -k2*p + noise. Yields (Tick, perps_dict) where
    perps_dict carries funding / oi / mark / liq_long / liq_short
    (liquidation NOTIONALS for that tick). Results are SYNTHETIC.
    """
    r = random.Random(seed)
    p, mid = 0.0, start
    oi = 100000.0
    for ts in range(n):
        p = 0.97 * p + r.gauss(0, 0.25)
        flow = p + r.gauss(0, 1.0)
        mid *= 1 + signal * p + r.gauss(0, 0.0003)
        base = 5.0
        bv = max(0.0, base + 2 * flow + r.gauss(0, 1)); sv = max(0.0, base - 2 * flow + r.gauss(0, 1))
        sp = 0.01
        bids = tuple((mid - sp / 2 - i * sp, 2 + abs(r.gauss(0, 1)) * 3) for i in range(5))
        asks = tuple((mid + sp / 2 + i * sp, 2 + abs(r.gauss(0, 1)) * 3) for i in range(5))
        # --- perps observables, driven by the same hidden pressure p ---
        funding = 0.0001 + perps_signal * 2.5 * p + r.gauss(0, 0.0002)
        oi *= 1 + perps_signal * 0.5 * p + r.gauss(0, 0.0002)
        liq_long = max(0.0, -perps_signal * 80000.0 * p + r.gauss(0, 20)) if p < -0.5 else max(0.0, r.gauss(0, 5))
        liq_short = max(0.0, perps_signal * 80000.0 * p + r.gauss(0, 20)) if p > 0.5 else max(0.0, r.gauss(0, 5))
        mark = mid * (1 - perps_signal * 2.0 * p + r.gauss(0, 0.0002))
        perps = {"funding": funding, "oi": oi, "mark": mark,
                 "liq_long": liq_long, "liq_short": liq_short}
        yield Tick(ts, bids, asks, bv, sv), perps
