"""Causal microstructure feature engine. Every feature at time t uses only events with ts <= t.

OFI: Cont-Kukanov-Stoikov order flow imbalance at the top of book.
Hawkes branching ratio: moment estimate from the Fano factor of 1s trade counts
(for an exponential-kernel Hawkes process, Var/Mean ~ 1/(1-n)^2 over long bins) - an approximation, not an MLE fit.
Flicker: share of displayed depth that vanished between snapshots without being traded (deceptive-liquidity proxy).
"""
import math
from collections import deque

EPS = 1e-12


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


class SymbolFeatures:
    def __init__(self, sym):
        self.sym = sym
        self.book = None
        self.prev_top = None
        self.prev_levels = None
        self.ofi = deque()
        self.tob_ewma = None
        self.trades = deque()
        self.cnt = {}
        self.sign_hist = deque(maxlen=100)
        self.mids = deque(maxlen=3000)
        self.var_ewma = None
        self.last_mid_ts = None
        self.flicker = 0.0
        self.vol_since_book = 0.0
        self.rate = None
        self.mark = None
        self.next_funding = None
        self.fund_hist = deque(maxlen=1500)
        self.last_fund_sample = 0.0
        self.oi = deque()
        self.liq = deque()
        self.liq_base_sell = None
        self.liq_base_buy = None
        self.last_ts = 0.0

    # ------------------------------------------------------------- ingestion
    def on_event(self, ev):
        self.last_ts = max(self.last_ts, ev.ts)
        getattr(self, "_" + ev.kind, lambda e: None)(ev)

    def _book(self, ev):
        bids, asks = ev.data["bids"], ev.data["asks"]
        if not bids or not asks:
            return
        bp, bq = bids[0]
        ap, aq = asks[0]
        if self.prev_top:
            pbp, pbq, pap, paq = self.prev_top
            e = (bq if bp >= pbp else 0) - (pbq if bp <= pbp else 0) - (aq if ap <= pap else 0) + (paq if ap >= pap else 0)
            self.ofi.append((ev.ts, e))
        # flicker: depth that disappeared at unchanged price levels, net of traded volume
        lv = {("b", p): q for p, q in bids[:5]}
        lv.update({("a", p): q for p, q in asks[:5]})
        if self.prev_levels:
            vanished = sum(max(0.0, q - lv[k]) for k, q in self.prev_levels.items() if k in lv)
            tot = sum(self.prev_levels.values()) + EPS
            fl = max(0.0, vanished - self.vol_since_book) / tot
            self.flicker = 0.95 * self.flicker + 0.05 * fl
        self.prev_levels, self.vol_since_book = lv, 0.0
        tob = (bq + aq) / 2
        self.tob_ewma = tob if self.tob_ewma is None else 0.995 * self.tob_ewma + 0.005 * tob
        self.prev_top, self.book = (bp, bq, ap, aq), ev.data
        mid = (bp + ap) / 2
        if self.last_mid_ts is None or ev.ts - self.last_mid_ts >= 1.0:
            if self.mids:
                r = math.log(mid / self.mids[-1][1])
                self.var_ewma = r * r if self.var_ewma is None else 0.97 * self.var_ewma + 0.03 * r * r
            self.mids.append((ev.ts, mid))
            self.last_mid_ts = ev.ts

    def _trade(self, ev):
        q = ev.data["q"]
        sgn = -q if ev.data["sell"] else q
        self.trades.append((ev.ts, sgn, q))
        self.sign_hist.append(0 if ev.data["sell"] else 1)
        sec = int(ev.ts)
        self.cnt[sec] = self.cnt.get(sec, 0) + 1
        self.vol_since_book += q

    def _funding(self, ev):
        self.rate, self.mark, self.next_funding = ev.data["rate"], ev.data["mark"], ev.data["next"]
        if ev.ts - self.last_fund_sample >= 60:
            self.fund_hist.append(self.rate)
            self.last_fund_sample = ev.ts

    def _oi(self, ev):
        self.oi.append((ev.ts, ev.data["oi"]))

    def _liq(self, ev):
        self.liq.append((ev.ts, ev.data["side"], ev.data["q"] * ev.data["p"]))

    # ------------------------------------------------------------- snapshot
    def snapshot(self, now):
        if not self.book or len(self.mids) < 30 or not self.var_ewma:
            return None
        while self.ofi and self.ofi[0][0] < now - 30:
            self.ofi.popleft()
        while self.trades and self.trades[0][0] < now - 30:
            self.trades.popleft()
        for k in [k for k in self.cnt if k < now - 300]:
            del self.cnt[k]
        while self.liq and self.liq[0][0] < now - 300:
            self.liq.popleft()
        while self.oi and self.oi[0][0] < now - 900:
            self.oi.popleft()
        b, a = self.book["bids"], self.book["asks"]
        bp, bq = b[0]
        ap, aq = a[0]
        mid = (bp + ap) / 2
        d5b, d5a = sum(q for _, q in b[:5]), sum(q for _, q in a[:5])
        micro = (bp * aq + ap * bq) / (bq + aq + EPS)
        ofi_norm = _clip(sum(e for _, e in self.ofi) / ((self.tob_ewma or 1) + EPS), -20, 20)
        buy = sum(q for _, s, q in self.trades if s > 0)
        sell = sum(q for _, s, q in self.trades if s < 0)
        # Hawkes branching ratio (Fano-factor approximation)
        base = int(now) - 300
        counts = [self.cnt.get(base + i, 0) for i in range(300)]
        m = sum(counts) / 300
        var = sum((c - m) ** 2 for c in counts) / 300
        hawkes_n = 0.0 if m < 0.05 else _clip(1 - 1 / math.sqrt(max(var / m, 1.0)), 0.0, 0.95)
        # flow entropy (1 = random, 0 = one-sided)
        if len(self.sign_hist) >= 30:
            p1 = sum(self.sign_hist) / len(self.sign_hist)
            ent = 0.0 if p1 in (0, 1) else -(p1 * math.log2(p1) + (1 - p1) * math.log2(1 - p1))
        else:
            ent = 1.0
        # funding / OI / liquidations
        if len(self.fund_hist) >= 30:
            mu = sum(self.fund_hist) / len(self.fund_hist)
            sd = math.sqrt(sum((x - mu) ** 2 for x in self.fund_hist) / len(self.fund_hist)) or 1e-9
            fz = _clip(((self.rate or 0) - mu) / sd, -6, 6)
        else:
            fz = 0.0
        oi_chg = 0.0
        if len(self.oi) >= 2:
            first = next((o for t, o in self.oi if t >= now - 300), None)
            span = self.oi[-1][0] - next((t for t, _ in self.oi if t >= now - 300), now)
            if first and span >= 120:
                oi_chg = self.oi[-1][1] / first - 1
        ls = sum(n for t, s, n in self.liq if s == "SELL" and t >= now - 60)   # longs liquidated
        lb = sum(n for t, s, n in self.liq if s == "BUY" and t >= now - 60)    # shorts liquidated
        self.liq_base_sell = ls if self.liq_base_sell is None else 0.99 * self.liq_base_sell + 0.01 * ls
        self.liq_base_buy = lb if self.liq_base_buy is None else 0.99 * self.liq_base_buy + 0.01 * lb
        vol1 = math.sqrt(self.var_ewma)
        return {
            "sym": self.sym, "ts": now, "mid": mid, "bid": bp, "ask": ap,
            "spread_bps": (ap - bp) / mid * 1e4, "vol_1s": vol1,
            "ofi_norm": ofi_norm, "trade_imb": (buy - sell) / (buy + sell + EPS),
            "depth_imb": (d5b - d5a) / (d5b + d5a + EPS), "micro_dev_bps": (micro - mid) / mid * 1e4,
            "flicker": self.flicker, "depth_top5": d5b + d5a, "hawkes_n": hawkes_n, "flow_entropy": ent,
            "funding_rate": self.rate or 0.0, "funding_z": fz, "oi_chg_5m": oi_chg,
            "liq_sell_60": ls, "liq_buy_60": lb,
            "liq_sell_ratio": ls / (self.liq_base_sell + 1000.0), "liq_buy_ratio": lb / (self.liq_base_buy + 1000.0),
            "hours_to_funding": max(0.0, ((self.next_funding or now) - now) / 3600),
        }


class FeatureEngine:
    def __init__(self):
        self.s = {}

    def on_event(self, ev):
        self.s.setdefault(ev.symbol, SymbolFeatures(ev.symbol)).on_event(ev)

    def snapshot(self, sym, now):
        st = self.s.get(sym)
        return st.snapshot(now) if st else None

    def book(self, sym):
        st = self.s.get(sym)
        return st.book if st else None
