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
