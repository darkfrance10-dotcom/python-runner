"""Streaming microstructure feature engine (one instance per venue+symbol).

Leak-free by construction: `compute(ts)` only reads finalized 1-second bars, the current book and
running state built from events with event-time <= ts. (tests/test_features.py verifies truncation invariance.)

Several features are PROXIES (documented in docs/MATH.md); none is evidence of hidden liquidity by itself.
"""
from __future__ import annotations
import math
from collections import deque
import numpy as np
from .hawkes import OnlineHawkes

FEATURE_NAMES = [
    "spread_bps", "queue_imb", "depth_imb5", "depth_imb_w", "micro_disp_bps", "liq_change", "near_depth_log",
    "tf_imb_10", "tf_imb_60", "ofi_z10", "ofi_tf_div", "vpin",
    "hawkes_n", "hawkes_dir", "hawkes_load",
    "ret_10", "ret_60", "vol_ratio", "kyle_lambda", "impact_asym", "entropy", "absorption",
    "liq_vol_decouple", "liq_pressure", "xv_lead", "xv_basis_bps", "funding_bps", "premium_bps",
]
FEATURE_GROUPS = {
    "book": ["spread_bps", "queue_imb", "depth_imb5", "depth_imb_w", "micro_disp_bps", "liq_change", "near_depth_log"],
    "flow": ["tf_imb_10", "tf_imb_60", "ofi_z10", "ofi_tf_div", "vpin"],
    "hawkes": ["hawkes_n", "hawkes_dir", "hawkes_load"],
    "price": ["ret_10", "ret_60", "vol_ratio", "kyle_lambda", "impact_asym", "entropy", "absorption"],
    "h4_liquidity_vol": ["liq_vol_decouple"],
    "liquidation": ["liq_pressure"],
    "crossvenue": ["xv_lead", "xv_basis_bps"],
    "derivs": ["funding_bps", "premium_bps"],
}


def entropy(values, bins=8):
    if len(values) < 8: return 0.0
    lo, hi = min(values), max(values)
    if hi <= lo: return 0.0
    cnt = [0] * bins
    for v in values: cnt[min(bins - 1, int((v - lo) / (hi - lo) * bins))] += 1
    n = len(values)
    return -sum((c / n) * math.log(c / n) for c in cnt if c) / math.log(bins)


class Ewm:
    def __init__(self, alpha): self.a = alpha; self.m = None; self.v = 0.0
    def update(self, x):
        if self.m is None: self.m = x; return
        d = x - self.m; self.m += self.a * d; self.v = (1 - self.a) * (self.v + self.a * d * d)
    def z(self, x):
        sd = math.sqrt(self.v) if self.v > 0 else 0.0
        return 0.0 if sd < 1e-12 or self.m is None else (x - self.m) / sd
    @property
    def sd(self): return math.sqrt(self.v) if self.v > 0 else 0.0


class FeatureEngine:
    def __init__(self, horizon_s=60.0, levels=5):
        self.H = horizon_s; self.levels = levels
        self.bars = deque(maxlen=900)       # finalized 1s bars
        self.cur = None; self.cur_sec = None
        self.book = None; self.prev_touch = None; self.last_ts = None
        self.mid = None; self.last_mid_bar = None
        self.hk_buy = OnlineHawkes(); self.hk_sell = OnlineHawkes()
        self.vol_in_bucket = 0.0; self.buy_in_bucket = 0.0; self.bucket_size = None; self.bucket_imbs = deque(maxlen=50)
        self.vol_hist = deque(maxlen=300)
        self.ofi_ewm = Ewm(0.01); self.tf_ewm = Ewm(0.01)
        self.liq_events = deque(maxlen=500)
        self.mark = {}; self.depth_hist = deque(maxlen=60)
        self.n_trades = 0; self.n_books = 0

    # ---------------- ingestion ----------------
    def _new_bar(self, sec):
        return {"sec": sec, "buy": 0.0, "sell": 0.0, "ofi": 0.0, "n": 0, "mid": self.mid, "spread": 0.0, "nb": 0,
                "depth": 0.0, "depth_imb": 0.0, "buy_usd": 0.0, "sell_usd": 0.0}

    def _roll(self, ts):
        sec = int(math.floor(ts))
        if self.cur_sec is None:
            self.cur_sec = sec; self.cur = self._new_bar(sec); return
        while sec > self.cur_sec:
            self._finalize(); self.cur_sec += 1; self.cur = self._new_bar(self.cur_sec)

    def _finalize(self):
        b = self.cur; b["mid"] = self.mid
        if b["nb"]: b["spread"] /= b["nb"]
        self.bars.append(b)
        tot = b["buy"] + b["sell"]
        if tot > 0: self.vol_hist.append(tot)
        self.ofi_ewm.update(b["ofi"])
        if b["buy"] + b["sell"] > 0: self.tf_ewm.update((b["buy"] - b["sell"]) / (b["buy"] + b["sell"]))
        self.depth_hist.append(b["depth"] if b["depth"] > 0 else (self.depth_hist[-1] if self.depth_hist else 0.0))

    def on_trade(self, ts, price, qty, side):
        self._roll(ts); self.last_ts = ts; self.n_trades += 1
        b = self.cur
        if side == "BUY": b["buy"] += qty; b["buy_usd"] += qty * price; self.hk_buy.add(ts)
        else: b["sell"] += qty; b["sell_usd"] += qty * price; self.hk_sell.add(ts)
        b["n"] += 1
        # VPIN-lite volume buckets
        self.vol_in_bucket += qty; self.buy_in_bucket += qty if side == "BUY" else 0.0
        if self.bucket_size is None:
            if len(self.vol_hist) >= 60: self.bucket_size = max(sum(self.vol_hist) / 50.0, 1e-9)
        elif self.vol_in_bucket >= self.bucket_size:
            v = self.vol_in_bucket; self.bucket_imbs.append(abs(2 * self.buy_in_bucket - v) / v)
            self.vol_in_bucket = 0.0; self.buy_in_bucket = 0.0
            self.bucket_size = max(sum(self.vol_hist) / 50.0, 1e-9)

    def on_book(self, ts, bids, asks):
        self._roll(ts); self.last_ts = ts; self.n_books += 1
        self.book = (bids, asks)
        pb, qb = bids[0]; pa, qa = asks[0]
        self.mid = (pb + pa) / 2.0
        if self.prev_touch is not None:   # Cont-Kukanov-Stoikov order-flow imbalance event
            ppb, pqb, ppa, pqa = self.prev_touch
            e = (qb if pb >= ppb else 0.0) - (pqb if pb <= ppb else 0.0) - (qa if pa <= ppa else 0.0) + (pqa if pa >= ppa else 0.0)
            self.cur["ofi"] += e
        self.prev_touch = (pb, qb, pa, qa)
        n = self.levels
        bd = sum(q for _, q in bids[:n]); ad = sum(q for _, q in asks[:n])
        b = self.cur; b["nb"] += 1; b["spread"] += (pa - pb) / self.mid * 1e4
        b["depth"] = (bd + ad) * self.mid; b["depth_imb"] = (bd - ad) / (bd + ad + 1e-12)

    def on_mark(self, ts, mark_px, index_px, funding):
        if mark_px: self.mark["mark"] = mark_px
        if index_px: self.mark["index"] = index_px
        if funding is not None: self.mark["funding"] = funding

    def on_liq(self, ts, side, qty, price):
        self.liq_events.append((ts, side, qty * price))

    # ---------------- helpers ----------------
    def mids(self, n):
        bs = list(self.bars)[-n:]
        return [b["mid"] for b in bs if b["mid"]]

    def bar_returns_bps(self, n=300):
        m = self.mids(n + 1)
        return [(m[i] / m[i - 1] - 1) * 1e4 for i in range(1, len(m))]

    def sigma_1s_bps(self, n=120):
        r = self.bar_returns_bps(n)
        return float(np.std(r)) if len(r) >= 20 else None

    def ready(self): return len(self.bars) >= 70 and self.book is not None

    # ---------------- features ----------------
    def compute(self, ts):
        if not self.ready(): return None
        self._roll(ts)
        bids, asks = self.book; pb, qb = bids[0]; pa, qa = asks[0]; mid = (pb + pa) / 2.0
        n = self.levels
        bd = sum(q for _, q in bids[:n]); ad = sum(q for _, q in asks[:n])
        wb = sum(q / (1 + i) for i, (_, q) in enumerate(bids[:n])); wa = sum(q / (1 + i) for i, (_, q) in enumerate(asks[:n]))
        micro = (pa * qb + pb * qa) / (qb + qa + 1e-12)
        bars = list(self.bars)
        last10, last60 = bars[-10:], bars[-60:]

        def imb(bs):
            b = sum(x["buy"] for x in bs); s = sum(x["sell"] for x in bs)
            return (b - s) / (b + s) if b + s > 0 else 0.0
        tf10, tf60 = imb(last10), imb(last60)
        ofi10 = sum(x["ofi"] for x in last10)
        ofi_sd = self.ofi_ewm.sd * math.sqrt(10) or 1.0
        ofi_z = max(-5, min(5, ofi10 / ofi_sd if ofi_sd > 0 else 0.0))
        tf_z = max(-5, min(5, self.tf_ewm.z(tf10)))
        depth_now = (bd + ad) * mid
        dh = [d for d in self.depth_hist if d > 0]
        liq_change = math.log(depth_now / (sum(dh[-30:]) / len(dh[-30:]))) if dh and depth_now > 0 else 0.0
        mids = self.mids(61)
        ret10 = (mids[-1] / mids[-11] - 1) * 1e4 if len(mids) > 11 else 0.0
        ret60 = (mids[-1] / mids[0] - 1) * 1e4 if len(mids) > 20 else 0.0
        r = self.bar_returns_bps(300)
        s_short = float(np.std(r[-10:])) if len(r) >= 10 else 0.0
        s_long = float(np.std(r)) if len(r) >= 30 else 0.0
        vol_ratio = math.log((s_short + 1e-6) / (s_long + 1e-6))
        # Kyle lambda: bps move per $1000 net signed notional, rolling 60 bars (OLS slope through origin-centered data)
        xs = [(x["buy_usd"] - x["sell_usd"]) / 1000.0 for x in last60]
        ys = [(last60[i]["mid"] / last60[i - 1]["mid"] - 1) * 1e4 if i > 0 and last60[i]["mid"] and last60[i - 1]["mid"] else 0.0 for i in range(len(last60))]
        xa, ya = np.array(xs), np.array(ys)
        vx = float(np.var(xa)); kyle = float(np.cov(xa, ya)[0, 1] / vx) if vx > 1e-12 else 0.0
        up = xa > 0; dn = xa < 0
        lam_up = float(np.sum(xa[up] * ya[up]) / (np.sum(xa[up] ** 2) + 1e-12)) if up.any() else 0.0
        lam_dn = float(np.sum(xa[dn] * ya[dn]) / (np.sum(xa[dn] ** 2) + 1e-12)) if dn.any() else 0.0
        impact_asym = max(-5, min(5, lam_up - lam_dn))
        # absorption proxy: strong aggressive flow with little price response => opposing passive liquidity
        flow_strength = tf10; absorption = -flow_strength if abs(flow_strength) > 0.25 and abs(ret10) < 0.35 * (s_long * math.sqrt(10) + 1e-6) else 0.0
        # hawkes
        for h in (self.hk_buy, self.hk_sell): h.maybe_refit(ts)
        lb, ls = self.hk_buy.intensity(ts), self.hk_sell.intensity(ts)
        nb, ns = self.hk_buy.branching(), self.hk_sell.branching()
        if lb is not None and ls is not None:
            hawkes_n = 0.5 * (nb + ns); hawkes_dir = math.log((lb + 1e-3) / (ls + 1e-3))
            hawkes_load = math.log((lb + ls + 1e-3) / (self.hk_buy.baseline() + self.hk_sell.baseline() + 1e-3))
        else: hawkes_n = hawkes_dir = hawkes_load = 0.0
        vpin = sum(self.bucket_imbs) / len(self.bucket_imbs) if len(self.bucket_imbs) >= 10 else 0.0
        # liquidation pressure: net forced-selling notional (positive = forced sells dumping, bearish) last 60s, in $k
        lp = 0.0
        for (t, side, usd) in self.liq_events:
            if ts - 60 <= t <= ts: lp += usd if side == "SELL" else -usd
        liq_pressure = max(-50, min(50, lp / 1e5))
        liq_vol = (-liq_change) - max(-1.0, min(1.0, vol_ratio))   # H4: depth thinning not explained by volatility
        ent = entropy(r[-60:])
        mk, ix, fr = self.mark.get("mark"), self.mark.get("index"), self.mark.get("funding")
        f = {
            "spread_bps": (pa - pb) / mid * 1e4, "queue_imb": (qb - qa) / (qb + qa + 1e-12),
            "depth_imb5": (bd - ad) / (bd + ad + 1e-12), "depth_imb_w": (wb - wa) / (wb + wa + 1e-12),
            "micro_disp_bps": (micro - mid) / mid * 1e4, "liq_change": liq_change,
            "near_depth_log": math.log(max(depth_now, 1.0)),
            "tf_imb_10": tf10, "tf_imb_60": tf60, "ofi_z10": ofi_z, "ofi_tf_div": ofi_z - tf_z, "vpin": vpin,
            "hawkes_n": hawkes_n, "hawkes_dir": max(-5, min(5, hawkes_dir)), "hawkes_load": max(-5, min(5, hawkes_load)),
            "ret_10": ret10, "ret_60": ret60, "vol_ratio": vol_ratio, "kyle_lambda": max(-50, min(50, kyle)), "impact_asym": impact_asym,
            "entropy": ent, "absorption": absorption, "liq_vol_decouple": liq_vol, "liq_pressure": liq_pressure,
            "xv_lead": 0.0, "xv_basis_bps": 0.0,
            "funding_bps": (fr * 1e4) if fr is not None else 0.0,
            "premium_bps": ((mk / ix - 1) * 1e4) if (mk and ix) else 0.0,
        }
        sig1 = self.sigma_1s_bps(120) or 0.0
        meta = {"mid": mid, "bid": pb, "ask": pa, "sigma_1s_bps": sig1, "sigma_h_bps": sig1 * math.sqrt(self.H),
                "depth_usd": depth_now, "bids": bids, "asks": asks, "ts": ts}
        return f, meta


def cross_venue(primary: FeatureEngine, others, f):
    """Fill xv_* in f: lead = other-venue 3s return minus primary 3s return (catch-up signal); basis = other mid - primary mid."""
    leads = []; basis = []
    p3 = primary.mids(4)
    if len(p3) < 4 or primary.mid is None: return f
    pr = (p3[-1] / p3[0] - 1) * 1e4
    for o in others:
        m = o.mids(4)
        if len(m) < 4 or o.mid is None: continue
        leads.append((m[-1] / m[0] - 1) * 1e4 - pr); basis.append((o.mid / primary.mid - 1) * 1e4)
    if leads: f["xv_lead"] = float(np.mean(leads)); f["xv_basis_bps"] = float(np.mean(basis))
    return f
