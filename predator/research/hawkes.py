"""Exponential-kernel Hawkes process: lambda(t) = mu + alpha * sum_i exp(-beta (t - t_i)).

Fitting: EM with fixed beta (grid-selected by log-likelihood), O(N) per iteration via the recursion
A_i = exp(-beta dt_i) (1 + A_{i-1}). Branching ratio n = alpha/beta (n -> 1 means near-critical clustering).
This is a univariate fit per side (buy / sell aggressors), not a full cross-excitation multivariate model.
"""
from __future__ import annotations
import math
import numpy as np


def loglik(times, T, mu, alpha, beta):
    t = np.asarray(times, float)
    if len(t) == 0: return -mu * T
    A = np.zeros(len(t)); dt = np.diff(t)
    for i in range(1, len(t)): A[i] = math.exp(-beta * dt[i - 1]) * (1.0 + A[i - 1])
    lam = mu + alpha * A
    comp = mu * T + (alpha / beta) * np.sum(1.0 - np.exp(-beta * (T - t)))
    return float(np.sum(np.log(lam)) - comp)


def fit_em(times, T=None, beta=1.0, iters=20):
    t = np.asarray(times, float)
    n = len(t)
    if n < 10: return None
    t0 = t[0]; t = t - t0; T = (T if T is not None else t[-1]) - t0
    if T <= 0: return None
    mu = n / T * 0.5; alpha = beta * 0.3
    dt = np.diff(t); decay = np.exp(-beta * dt)
    G = np.sum(1.0 - np.exp(-beta * (T - t))) / beta
    for _ in range(iters):
        A = np.zeros(n)
        for i in range(1, n): A[i] = decay[i - 1] * (1.0 + A[i - 1])
        lam = mu + alpha * A
        p_bg = mu / lam
        mu_new = float(np.sum(p_bg) / T)
        alpha_new = float(np.sum(1.0 - p_bg) / G)
        if abs(mu_new - mu) < 1e-9 and abs(alpha_new - alpha) < 1e-9: mu, alpha = mu_new, alpha_new; break
        mu, alpha = mu_new, alpha_new
    alpha = min(alpha, 0.999 * beta)  # enforce stationarity
    return {"mu": mu, "alpha": alpha, "beta": beta, "n": alpha / beta, "ll": loglik(t, T, mu, alpha, beta)}


def fit_best(times, T=None, betas=(0.3, 1.0, 3.0)):
    best = None
    for b in betas:
        f = fit_em(times, T, b)
        if f and (best is None or f["ll"] > best["ll"]): best = f
    return best


class OnlineHawkes:
    """Tracks the current intensity for a fitted (mu, alpha, beta) and refits periodically."""

    def __init__(self, window_events=400, refit_every_s=30.0, min_events=40):
        self.times = []; self.window = window_events; self.refit_every = refit_every_s; self.min_events = min_events
        self.params = None; self.R = 0.0; self.last_t = None; self._last_fit = -1e18

    def add(self, t):
        if self.params and self.last_t is not None: self.R = self.R * math.exp(-self.params["beta"] * max(0.0, t - self.last_t))
        self.R += 1.0; self.last_t = t
        self.times.append(t)
        if len(self.times) > self.window: del self.times[: len(self.times) - self.window]

    def maybe_refit(self, now):
        if now - self._last_fit < self.refit_every or len(self.times) < self.min_events: return
        self._last_fit = now
        f = fit_best(self.times, T=now)
        if f:
            self.params = f; R = 0.0; prev = None
            for t in self.times:
                if prev is not None: R *= math.exp(-f["beta"] * (t - prev))
                R += 1.0; prev = t
            self.R = R; self.last_t = prev

    def intensity(self, now):
        if not self.params or self.last_t is None: return None
        R = self.R * math.exp(-self.params["beta"] * max(0.0, now - self.last_t))
        return self.params["mu"] + self.params["alpha"] * R

    def branching(self): return self.params["n"] if self.params else None
    def baseline(self): return self.params["mu"] if self.params else None


def simulate(mu, alpha, beta, T, rng):
    """Ogata thinning simulation (used for tests / synthetic markets)."""
    t = 0.0; out = []; lam_extra = 0.0
    while True:
        lam_bar = mu + lam_extra
        w = rng.exponential(1.0 / lam_bar); t_new = t + w
        if t_new > T: break
        lam_extra *= math.exp(-beta * w)
        if rng.random() * lam_bar <= mu + lam_extra:
            out.append(t_new); lam_extra += alpha
        t = t_new
    return out
