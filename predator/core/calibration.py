"""Probability calibration for the core LPI (Stage 2, audit F-04).

Platt scaling (logistic map on the logit of the raw model output), with the
exact invariant the v1 engine violated:

- The calibrator trains ONLY on RAW model outputs. ``add_raw(raw_p, y)``
  stores ``logit(raw_p)``; calibrated outputs are NEVER fed back. Buffer
  entries are stamped with the calibrator version active when they were
  added, so a test can prove no post-fit entry is a calibrated value.
- Held-out acceptance: refit on the first 70% of the buffer, accept the new
  (a, b) only if log-loss on the held-out 30% improves by more than 1e-4.
  Until the first accepted fit, ``apply`` is the identity.
- ``apply`` clips inputs away from 0/1 so the logit never explodes.

This is a single-sided calibrator: the core LPI outputs one p_up per
forecast (p_down = 1 - p_up), so there is no second calibrator that could
be fed the wrong side (the v1 bug shape).
"""
import math
from collections import deque

import numpy as np


def _logit(p):
    p = max(1e-6, min(1 - 1e-6, p))
    return math.log(p / (1 - p))


def _sigmoid(x):
    return 1 / (1 + math.exp(-max(-30, min(30, x))))


class Platt:
    """Platt scaling trained on raw outputs only, with held-out acceptance.

    ``fit_intercept=False`` fits the slope ``a`` only (``b`` stays 0).
    The intercept absorbs the label base rate — safe when the base rate is
    stable (h=30: it adds ~+0.04 OOS skill), harmful when the base rate
    drifts inside the calibration window (h>=300 on a random-walk level:
    measured train-fitted (a=0.44, b=0.53) vs test-refit (a=0.97, b=0.00);
    the stale intercept turned test skill_cal -0.08 while skill_raw was
    +0.03). With a weak signal the cost of IGNORING the base rate is
    (Δbase)² ≈ 0.003 in Brier, while a stale intercept costs ~0.03 — so
    long-horizon heads use slope-only calibration.
    """

    def __init__(self, min_samples=300, refit_every=100, fit_intercept=True):
        self.a, self.b, self.version = 1.0, 0.0, 0
        # (logit(raw_p), y, version_when_added) — capped; raw only, by construction.
        self.buf = deque(maxlen=3000)
        self.min_samples, self.refit_every = min_samples, refit_every
        self.fit_intercept = fit_intercept
        self.n_raw = 0  # number of raw outputs ever added (audit counter)

    def apply(self, p):
        """Map a RAW model probability to a calibrated one (identity pre-fit)."""
        if self.version == 0:
            return p
        return _sigmoid(self.a * _logit(p) + self.b)

    def add_raw(self, raw_p, y):
        """Record one RAW model output with its matured label (0/1).

        Callers must pass the raw output stored at forecast time — never the
        value returned by ``apply``. The LPI pending queue stores the raw
        output for exactly this reason (v1 stored it for p_up but overwrote
        p_down in place; here there is only one side and it is stored raw).
        """
        self.buf.append((_logit(raw_p), float(y), self.version))
        self.n_raw += 1
        # NOTE: the trigger uses the monotonic n_raw, NOT len(buf): once the
        # capped deque is full, len(buf) % refit_every == 0 stays true
        # forever and refit would run on EVERY label (measured: the 40k-tick
        # ablation went from ~20 s to >120 s). v1's Platt has the same
        # latent bug (prediction_engine.py: Platt.add, len-based trigger).
        if len(self.buf) >= self.min_samples and self.n_raw % self.refit_every == 0:
            self.refit()

    @staticmethod
    def _ll(a, b, z, y):
        p = np.clip(1 / (1 + np.exp(-(a * z + b))), 1e-6, 1 - 1e-6)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())

    def refit(self):
        if len(self.buf) < self.min_samples:
            return False
        z = np.array([e[0] for e in self.buf])
        y = np.array([e[1] for e in self.buf])
        cut = int(len(z) * 0.7)
        a, b = self.a, self.b
        for _ in range(300):
            p = 1 / (1 + np.exp(-(a * z[:cut] + b)))
            a -= 0.05 * (((p - y[:cut]) * z[:cut]).mean() + 1e-3 * (a - 1))
            if self.fit_intercept:
                b -= 0.05 * (p - y[:cut]).mean()
        if self._ll(a, b, z[cut:], y[cut:]) < self._ll(self.a, self.b, z[cut:], y[cut:]) - 1e-4:
            self.a, self.b, self.version = a, b, self.version + 1
            return True
        return False

    # ------------------------------------------------------------- persistence
    def state_dict(self):
        return {"a": self.a, "b": self.b, "version": self.version,
                "n_raw": self.n_raw,
                "buf": [[z, y, v] for z, y, v in self.buf],
                "min_samples": self.min_samples,
                "refit_every": self.refit_every,
                "fit_intercept": self.fit_intercept}

    @classmethod
    def from_state(cls, d):
        obj = cls(min_samples=d.get("min_samples", 300),
                  refit_every=d.get("refit_every", 100),
                  fit_intercept=d.get("fit_intercept", True))
        obj.a, obj.b, obj.version = d["a"], d["b"], d["version"]
        obj.n_raw = d.get("n_raw", len(d["buf"]))
        obj.buf = deque([(float(z), float(y), int(v)) for z, y, v in d["buf"]],
                        maxlen=3000)
        return obj
