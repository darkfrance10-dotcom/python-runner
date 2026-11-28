"""Gaussian HMM (diag covariance, EM) implemented in numpy. Online use is forward FILTERING only (causal).
States are ordered by volatility: QUIET < ACTIVE < STRESSED. Until fitted the regime is UNKNOWN => no trading."""
import json, os
import numpy as np

NAMES = {2: ["QUIET", "STRESSED"], 3: ["QUIET", "ACTIVE", "STRESSED"], 4: ["QUIET", "ACTIVE", "VOLATILE", "STRESSED"]}


class GaussianHMM:
    def __init__(self, k=3):
        self.k = k
        self.alpha = None

    def _logB(self, X):
        return -0.5 * (np.log(2 * np.pi * self.var)[None] + (X[:, None, :] - self.mu[None]) ** 2 / self.var[None]).sum(-1)

    def fit(self, X, iters=40):
        X = np.asarray(X, float)
        n, d = X.shape
        order = np.argsort(X[:, 0])
        groups = np.array_split(order, self.k)
        self.mu = np.array([X[g].mean(0) for g in groups])
        self.var = np.array([X[g].var(0) + 1e-3 for g in groups])
        self.A = np.full((self.k, self.k), 0.05 / max(self.k - 1, 1))
        np.fill_diagonal(self.A, 0.95)
        self.pi = np.full(self.k, 1 / self.k)
        for _ in range(iters):
            lb = self._logB(X)
            B = np.exp(lb - lb.max(1, keepdims=True)) + 1e-300
            al, c = np.zeros((n, self.k)), np.zeros(n)
            a = self.pi * B[0]; c[0] = a.sum(); al[0] = a / c[0]
            for t in range(1, n):
                a = (al[t - 1] @ self.A) * B[t]; c[t] = a.sum(); al[t] = a / c[t]
            be = np.ones((n, self.k))
            for t in range(n - 2, -1, -1):
                be[t] = (self.A @ (B[t + 1] * be[t + 1])) / c[t + 1]
            g = al * be; g /= g.sum(1, keepdims=True)
            xi = (al[:-1, :, None] * self.A[None] * (B[1:] * be[1:])[:, None, :] / c[1:, None, None]).sum(0)
            self.pi = g[0]
            self.A = xi / xi.sum(1, keepdims=True)
            gs = g.sum(0)[:, None]
            self.mu = (g.T @ X) / gs
            self.var = np.maximum((g.T @ X ** 2) / gs - self.mu ** 2, 1e-4)
        o = np.argsort(self.mu[:, 0])               # order states by volatility
        self.mu, self.var, self.pi, self.A = self.mu[o], self.var[o], self.pi[o], self.A[o][:, o]
        self.alpha = None
        return self

    def step(self, x):
        b = np.exp(self._logB(np.asarray(x, float)[None])[0] - self._logB(np.asarray(x, float)[None])[0].max()) + 1e-300
        a = (self.pi if self.alpha is None else self.alpha @ self.A) * b
        self.alpha = a / a.sum()
        return self.alpha

    def to_dict(self):
        return {k: getattr(self, k).tolist() for k in ("mu", "var", "A", "pi")} | {"k": self.k}

    @staticmethod
    def from_dict(d):
        m = GaussianHMM(d["k"])
        for k in ("mu", "var", "A", "pi"):
            setattr(m, k, np.array(d[k]))
        return m


class RegimeDetector:
    def __init__(self, k=3, min_samples=2000, model_dir="data/models"):
        self.k, self.min_n, self.dir = k, min_samples, model_dir
        self.buf, self.hmm, self.version = [], None, 0
        self.xm = self.xs = None
        self.last = ("UNKNOWN", 0.0)
        os.makedirs(model_dir, exist_ok=True)

    @staticmethod
    def vec(f):
        import math
        return [math.log(f["vol_1s"] + 1e-7), abs(f["ofi_norm"]), f["hawkes_n"]]

    def fit(self, X):
        X = np.asarray(X, float)
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-9
        self.hmm = GaussianHMM(self.k).fit((X - self.xm) / self.xs)
        self.version += 1
        with open(os.path.join(self.dir, f"regime_v{self.version}.json"), "w") as fh:   # full version history
            json.dump({"hmm": self.hmm.to_dict(), "xm": self.xm.tolist(), "xs": self.xs.tolist(), "n": len(X)}, fh)

    def update(self, f):
        x = self.vec(f)
        if self.hmm is None:
            self.buf.append(x)
            if len(self.buf) >= self.min_n:
                self.fit(self.buf)
            self.last = ("UNKNOWN", 0.0)
            return self.last
        post = self.hmm.step((np.array(x) - self.xm) / self.xs)
        i = int(post.argmax())
        self.last = (NAMES[self.k][i], float(post[i]))
        return self.last
