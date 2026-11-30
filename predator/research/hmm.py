"""Diagonal-Gaussian hidden Markov model: Baum-Welch (scaled) + online forward filter. numpy only."""
from __future__ import annotations
import numpy as np


class GaussianHMM:
    def __init__(self, k=3, seed=0):
        self.k = k; self.seed = seed; self.fitted = False

    def _logpdf(self, X):
        d = X.shape[1]
        var = self.var[None, :, :]
        return -0.5 * (np.sum((X[:, None, :] - self.mu[None]) ** 2 / var, axis=2) + np.sum(np.log(var), axis=2) + d * np.log(2 * np.pi))

    def fit(self, X, iters=30):
        X = np.asarray(X, float); n, d = X.shape; k = self.k
        if n < 10 * k: return False
        order = np.argsort(X[:, 0]); chunks = np.array_split(order, k)   # init by quantiles of feature 0 (volatility)
        self.mu = np.array([X[c].mean(0) for c in chunks]); self.var = np.array([X[c].var(0) + 1e-6 for c in chunks])
        self.A = np.full((k, k), 0.1 / max(k - 1, 1)); np.fill_diagonal(self.A, 0.9); self.pi = np.full(k, 1.0 / k)
        prev = -1e300
        for _ in range(iters):
            lp = self._logpdf(X); m = lp.max(1, keepdims=True); B = np.exp(lp - m)
            alpha = np.zeros((n, k)); c = np.zeros(n)
            a = self.pi * B[0]; c[0] = a.sum() + 1e-300; alpha[0] = a / c[0]
            for t in range(1, n):
                a = (alpha[t - 1] @ self.A) * B[t]; c[t] = a.sum() + 1e-300; alpha[t] = a / c[t]
            beta = np.ones((n, k))
            for t in range(n - 2, -1, -1): beta[t] = (self.A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
            gamma = alpha * beta; gamma /= gamma.sum(1, keepdims=True)
            xi = np.zeros((k, k))
            for t in range(n - 1): xi += (alpha[t][:, None] * self.A * (B[t + 1] * beta[t + 1])[None, :]) / c[t + 1]
            self.pi = gamma[0] / gamma[0].sum(); self.A = xi / (xi.sum(1, keepdims=True) + 1e-12)
            w = gamma.sum(0)[:, None] + 1e-9
            self.mu = (gamma.T @ X) / w; self.var = (gamma.T @ (X ** 2)) / w - self.mu ** 2 + 1e-6
            ll = float(np.sum(np.log(c)) + m.sum())
            if ll - prev < 1e-4: break
            prev = ll
        o = np.argsort(self.mu[:, 0])   # state 0 = lowest feature-0 mean (low vol)
        self.mu, self.var, self.pi = self.mu[o], self.var[o], self.pi[o]; self.A = self.A[np.ix_(o, o)]
        self.fitted = True; self.belief = None
        return True

    def filter_step(self, x):
        x = np.asarray(x, float)[None, :]
        lp = self._logpdf(x)[0]; b = np.exp(lp - lp.max())
        prior = self.pi if self.belief is None else self.belief @ self.A
        post = prior * b; s = post.sum()
        self.belief = post / s if s > 0 else prior
        return self.belief

    def stationary_run_lengths(self): return 1.0 / np.maximum(1.0 - np.diag(self.A), 1e-9)
