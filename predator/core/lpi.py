"""LPI v0: online features from flow, price response and book imbalance, plus
an online logistic model trained ONLY on labels that have matured (no leakage)."""
import math
from collections import deque

class EWZ:
    def __init__(self, a=0.01): self.a, self.m, self.v, self.n = a, 0.0, 1.0, 0
    def z(self, x):
        self.n += 1
        d = x - self.m
        self.m += self.a * d
        self.v = (1 - self.a) * (self.v + self.a * d * d)
        return d / math.sqrt(self.v + 1e-12) if self.n > 50 else 0.0

class OnlineLogit:
    def __init__(self, k, lr=0.02, l2=1e-4):
        self.w, self.b, self.lr, self.l2 = [0.0] * k, 0.0, lr, l2
    def p(self, x):
        s = self.b + sum(w * v for w, v in zip(self.w, x))
        return 1 / (1 + math.exp(-max(-30, min(30, s))))
    def update(self, x, y):
        g = self.p(x) - y
        self.w = [w - self.lr * (g * v + self.l2 * w) for w, v in zip(self.w, x)]
        self.b -= self.lr * g

class LPI:
    NF = 4
    def __init__(self, horizon=30, window=10, learn=True):
        self.h, self.win, self.learn = horizon, window, learn
        self.mids, self.flows = deque(maxlen=window + 1), deque(maxlen=window)
        self.zf, self.zr = EWZ(), EWZ()
        self.model = OnlineLogit(self.NF)
        self.pending = deque()   # (ts, x, mid)
        self.hist_mid = {}

    def features(self, t):
        bd = sum(q for _, q in t.bids); ad = sum(q for _, q in t.asks)
        self.mids.append(t.mid); self.flows.append(t.buy_vol - t.sell_vol)
        if len(self.mids) <= self.win: return None
        flow = self.zf.z(sum(self.flows))
        ret = self.zr.z(math.log(self.mids[-1] / self.mids[0]))
        return [flow, ret, (bd - ad) / (bd + ad), flow - ret]  # last = flow not explained by price

    def step(self, t):
        """Returns p_up or None. Learns only from labels matured at t."""
        while self.pending and t.ts - self.pending[0][0] >= self.h:
            _, x0, m0 = self.pending.popleft()
            if self.learn: self.model.update(x0, 1.0 if t.mid > m0 else 0.0)
        x = self.features(t)
        if x is None: return None
        self.pending.append((t.ts, x, t.mid))
        return self.model.p(x)
