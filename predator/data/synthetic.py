"""Synthetic market generator with KNOWN planted effects, used to validate the pipeline.

It exists to answer two questions that real data cannot answer cheaply:
  (1) With NO planted edge (edge=0), does the system correctly refuse to trade / lose only costs?
  (2) With a planted edge, can the pipeline detect and monetize it net of costs?
It is NOT evidence about real markets. Real-data verdicts need recorded exchange data (`python -m predator collect`).

Planted effects (all default OFF except the structural noise):
  edge        bps/second drift per unit of hidden pressure h (visible through trade flow + book imbalance, noisily)
  h2          volatility amplification proportional to trade-clustering load (Hawkes-like excitation)  [H2]
  h3_lag_s    primary venue lags the leader venue by this many seconds                                   [H3]
  vac         liquidity vacuum (depth collapses 8 s) followed by a jump of `vac*10` bps, random sign     [H4]
  flip        in the 'active' regime the sign of the h->drift relation is reversed                      [H5]
"""
from __future__ import annotations
import math
import numpy as np
from .. import types as T
from .recorder import merge_sorted

PROFILES = {
    "BTCUSDT": dict(p0=60000.0, tick=0.1, sig=0.9, rate=7.0, size=0.04, depth=6.0),
    "ETHUSDT": dict(p0=3000.0, tick=0.01, sig=1.2, rate=4.0, size=0.6, depth=90.0),
    "SOLUSDT": dict(p0=150.0, tick=0.01, sig=1.8, rate=3.0, size=12.0, depth=1500.0),
}
SHARE = {"binance": 1.0, "bybit": 0.5, "okx": 0.3}
VOLM = (0.6, 1.0, 2.0); RATEM = (0.7, 1.0, 2.2)
LEVELS = 10


class SyntheticMarket:
    def __init__(self, seed=7, symbols=("BTCUSDT",), venues=("binance",), duration_s=3600.0, edge=0.0, h2=0.0,
                 h3_lag_s=0.0, vac=0.0, flip=0.0, start_ts=1_700_000_000.0, dt=0.1, sigma_scale=1.0, trade_noise=1.0, kappa=0.03):
        self.seed = seed; self.symbols = tuple(symbols); self.venues = tuple(venues); self.duration = duration_s
        self.edge = edge; self.h2 = h2; self.lag = h3_lag_s; self.vac = vac; self.flip = flip
        self.kappa = kappa; self.t0 = start_ts; self.dt = dt; self.sigma_scale = sigma_scale; self.trade_noise = trade_noise
        self.truth = {}

    # ---- latent paths (vectorised where possible, scalar loop for state recursions) ----
    def _latents(self, sym, rng):
        pf = PROFILES[sym]; N = int(self.duration / self.dt); dt = self.dt
        kappa = self.kappa; regime = 1; h = 0.0; ex = 0.0; vac_left = 0.0; vac_jump_pending = 0.0
        logF = np.zeros(N); H = np.zeros(N); REG = np.zeros(N, int); NT = np.zeros(N, int); DEP = np.ones(N); EX = np.zeros(N)
        JUMPS = []; x = 0.0
        sig_step = pf["sig"] * 1e-4 * math.sqrt(dt) * self.sigma_scale
        trans = np.array([[0.995, 0.005, 0.0], [0.002, 0.996, 0.002], [0.0, 0.01, 0.99]])
        for i in range(N):
            if rng.random() < 0.01:
                regime = int(rng.choice(3, p=trans[regime] / trans[regime].sum()))
            h += -kappa * h * dt + math.sqrt(2 * kappa * dt) * rng.standard_normal()
            lam = pf["rate"] * RATEM[regime] * (1.0 + ex) * dt
            n = int(rng.poisson(lam)); ex = min(5.0, ex * math.exp(-dt / 4.0) + 0.008 * n)   # branching ratio < 1 even in the active regime
            vm = VOLM[regime] * (1.0 + self.h2 * min(ex, 3.0) / 3.0)
            sgn = -1.0 if (self.flip > 0 and regime == 2) else 1.0
            drift = self.edge * 1e-4 * h * sgn * dt
            jump = 0.0
            if self.vac_enabled and vac_left <= 0 and rng.random() < dt / 90.0:
                vac_left = 8.0; vac_jump_pending = self.vac * 10e-4 * (1 if rng.random() < 0.5 else -1)
            if vac_left > 0:
                DEP[i] = 0.25; vac_left -= dt
                if vac_left <= 0:
                    jump = vac_jump_pending; JUMPS.append((i, jump))
            x += drift + sig_step * vm * rng.standard_normal() + jump
            logF[i] = x; H[i] = h; REG[i] = regime; NT[i] = n; EX[i] = ex
        self.truth[sym] = {"logF": logF, "h": H, "regime": REG, "jumps": JUMPS, "ex": EX}
        return logF, H, REG, NT, DEP

    @property
    def vac_enabled(self): return self.vac is not None and self.vac != 0.0 or getattr(self, "_always_vac", False)

    def _venue_stream(self, sym, venue, logF, H, REG, NT, DEP, rng):
        pf = PROFILES[sym]; tick = pf["tick"]; dt = self.dt; N = len(logF)
        share = SHARE.get(venue, 0.5); lag = int(round(self.lag / dt)) if (venue == "binance" and self.lag > 0 and len(self.venues) > 1) else 0
        sz_b = np.full(LEVELS, pf["depth"]); sz_a = np.full(LEVELS, pf["depth"]); lvl = np.arange(LEVELS)
        offs = tick * lvl * (lvl + 1) / 2.0
        grow = 1.0 + 0.35 * lvl
        next_mark = 0.0; fund_step = 28800.0
        for i in range(N):
            ts = self.t0 + i * dt; j = max(0, i - lag)
            mid = pf["p0"] * math.exp(logF[j]); h = H[i]; reg = REG[i]
            if ts >= next_mark:
                nf = math.ceil((ts + 1) / fund_step) * fund_step
                yield T.mark(ts, venue, sym, mid, mid * (1 + 1e-5 * rng.standard_normal()), 0.0001, nf); next_mark = ts + 1.0
            tb = pf["depth"] * grow * math.exp(0.3 * h) * DEP[i]; ta = pf["depth"] * grow * math.exp(-0.3 * h) * DEP[i]
            sz_b += 0.3 * (tb - sz_b) + 0.12 * tb * rng.standard_normal(LEVELS)
            sz_a += 0.3 * (ta - sz_a) + 0.12 * ta * rng.standard_normal(LEVELS)
            np.clip(sz_b, 0.05 * pf["depth"], None, out=sz_b); np.clip(sz_a, 0.05 * pf["depth"], None, out=sz_a)
            spr = tick * (1 + (1 if reg == 2 else 0) + (1 if rng.random() < 0.1 else 0))
            bid = math.floor((mid - spr / 2) / tick) * tick; ask = bid + spr
            nt = int(rng.binomial(NT[i], share)) if NT[i] else 0
            if nt:
                pbuy = 1.0 / (1.0 + math.exp(-0.9 * h * self.trade_noise)); ts_list = sorted(rng.random(nt) * dt)
                for u in ts_list:
                    buy = rng.random() < pbuy; q = float(rng.lognormal(math.log(pf["size"]), 0.9))
                    if buy: yield T.trade(ts + u, venue, sym, float(round(ask, 8)), q, "BUY"); sz_a[0] = max(0.05 * pf["depth"], sz_a[0] - q)
                    else: yield T.trade(ts + u, venue, sym, float(round(bid, 8)), q, "SELL"); sz_b[0] = max(0.05 * pf["depth"], sz_b[0] - q)
            bids = [(float(round(bid - offs[k], 8)), float(sz_b[k])) for k in range(LEVELS)]
            asks = [(float(round(ask + offs[k], 8)), float(sz_a[k])) for k in range(LEVELS)]
            yield T.book(ts + dt, venue, sym, bids, asks)

    def _liqs(self, sym, venue, rng):
        pf = PROFILES[sym]
        for (i, jump) in self.truth[sym]["jumps"]:
            ts = self.t0 + i * self.dt + 0.2
            side = "SELL" if jump < 0 else "BUY"; price = pf["p0"] * math.exp(self.truth[sym]["logF"][i])
            for k in range(3): yield T.liq(ts + 0.3 * k, venue, sym, side, float(pf["size"] * 40), price)

    def events(self):
        streams = []
        for si, sym in enumerate(self.symbols):
            rng = np.random.default_rng(self.seed * 1000 + si)
            logF, H, REG, NT, DEP = self._latents(sym, rng)
            for vi, venue in enumerate(self.venues):
                vr = np.random.default_rng(self.seed * 1000 + 100 * (si + 1) + vi)
                streams.append(self._venue_stream(sym, venue, logF, H, REG, NT, DEP, vr))
                streams.append(self._liqs(sym, venue, vr))
        return merge_sorted(*streams)
