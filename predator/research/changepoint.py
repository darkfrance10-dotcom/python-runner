"""Change-point / drift detectors: two-sided standardized CUSUM and Page-Hinkley."""
from __future__ import annotations


class CUSUM:
    def __init__(self, k=0.5, h=5.0, alpha=0.01):
        self.k = k; self.h = h; self.alpha = alpha; self.m = 0.0; self.v = 1.0; self.n = 0; self.gp = 0.0; self.gn = 0.0

    def update(self, x):
        self.n += 1
        if self.n < 30:  # burn-in estimation
            d = x - self.m; self.m += d / self.n; self.v += (d * (x - self.m) - self.v) / self.n
            return 0
        sd = max(self.v, 1e-18) ** 0.5; z = (x - self.m) / sd
        self.gp = max(0.0, self.gp + z - self.k); self.gn = max(0.0, self.gn - z - self.k)
        fired = 1 if self.gp > self.h else (-1 if self.gn > self.h else 0)
        if fired: self.gp = self.gn = 0.0
        d = x - self.m; self.m += self.alpha * d; self.v += self.alpha * (d * d - self.v)
        return fired


class PageHinkley:
    """Detects an increase in the mean of a loss stream (model degradation)."""

    def __init__(self, delta=0.005, lam=3.0, alpha=0.999):
        self.delta = delta; self.lam = lam; self.alpha = alpha; self.mean = 0.0; self.n = 0; self.cum = 0.0; self.min = 0.0; self.alarm = False

    def update(self, x):
        self.n += 1; self.mean += (x - self.mean) / min(self.n, 1000)
        self.cum = self.alpha * self.cum + (x - self.mean - self.delta)
        self.min = min(self.min, self.cum)
        self.alarm = (self.cum - self.min) > self.lam
        return self.alarm

    def reset(self): self.cum = 0.0; self.min = 0.0; self.alarm = False
