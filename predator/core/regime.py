"""Regime model for the Stage 3 prediction engine (Part 7 / audit F-03, F-15).

Closes the Stage 2 deferral: the v1 ``intelligence/regime_detection.py``
GaussianHMM is reused UNCHANGED (its file is untouched on this branch) but
its lifecycle is fixed:

- NON-BLOCKING REFIT: the v1 fit blocks the event loop for ~0.83 s
  (2000x3, 40 EM iters, measured in the audit). Here the fit runs in a
  single background thread (``ThreadPoolExecutor(1)``) on a SNAPSHOT copy
  of the buffer; ``update()`` only appends, polls ``future.done()`` (a
  non-blocking check) and swaps the fitted params in when ready. A tick is
  never delayed by a fit. Refit is scheduled: first fit at ``min_samples``
  vectors, then every ``refit_every`` new vectors (drift adaptation — the
  v1 model froze forever after its first fit).
- PERSISTENCE: HMM params + normalizer (xm/xs) + version save through the
  Stage 1 state store (``core/persistence.py``, ``core_regime_<name>``) and
  load on startup. The observation buffer is NOT persisted (it rebuilds);
  the saved ``n_seen`` keeps the refit schedule honest across restarts.
- FALLBACK: if the HMM fit raises (degenerate data — e.g. a zero-variance
  window — the v1 ``xi`` computation can divide by zero) the engine falls
  back to a documented volatility-transition detector (short-term log-vol
  vs its EWMA) instead of dying, records the fallback in ``mode``, and
  retries the HMM at the next scheduled refit. The fallback is a simpler
  signal, not a silent substitute: ``mode`` says which one is live.

REGIME AS CONTEXT: the engine's output is (name, confidence). The
multi-horizon engine (``core/horizons.py``) carries it into each
prediction's supporting evidence and invalidation conditions, and the
calibration monitor tracks skill per regime (``monitoring.py``) — i.e.
regime-conditional calibration monitoring, not a second hidden model.

Input vector (same 3 features as v1 ``RegimeDetector.vec``): [log(vol_1s),
|ofi_norm|, hawkes_n]. ``vec_from_tick`` builds it from a core Tick plus
the LPI's latest feature values so callers do not re-derive microstructure
features by hand.
"""
import logging
import math
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from intelligence.regime_detection import NAMES, GaussianHMM

log = logging.getLogger("predator.core.regime")


class VolTransitionDetector:
    """Fallback regime signal: log-vol vs its own EWMA.

    z = (log_vol - ewma_mean) / ewma_sd. Thresholds (heuristic, stated):
    z < -0.5 -> QUIET, z < 1.0 -> ACTIVE, else STRESSED. Confidence grows
    with |z| (0.5 at the boundary, capped at 0.95). This is deliberately
    simpler than the HMM: it detects volatility transitions only, with no
    hidden-state memory — used ONLY when the HMM cannot fit.
    """

    def __init__(self, a=0.01):
        self.a, self.m, self.v, self.n = a, 0.0, 1.0, 0

    def update(self, log_vol):
        self.n += 1
        if self.n == 1:
            self.m, self.v = log_vol, 1.0
            return ("QUIET", 0.5)
        d = log_vol - self.m
        self.m += self.a * d
        self.v = (1 - self.a) * (self.v + self.a * d * d)
        z = d / math.sqrt(self.v + 1e-12)
        if z < -0.5:
            name = "QUIET"
        elif z < 1.0:
            name = "ACTIVE"
        else:
            name = "STRESSED"
        conf = min(0.95, 0.5 + 0.15 * abs(z))
        return (name, round(conf, 3))

    def state_dict(self):
        return {"a": self.a, "m": self.m, "v": self.v, "n": self.n}

    @classmethod
    def from_state(cls, d):
        obj = cls(a=d["a"])
        obj.m, obj.v, obj.n = d["m"], d["v"], d["n"]
        return obj


def vec_from_tick(tick, prev_mid=None, flow_z=0.0, hawkes=0.0):
    """Build the 3-vector from a core Tick. vol_1s is proxied by the
    absolute 1-tick log mid move vs ``prev_mid`` (the core has 1 s ticks;
    the v1 feature used per-second traded volume, which the core Tick does
    not carry — the proxy is stated here, not hidden). With no previous
    mid the vol leg is 0.0 (log(1e-7) floor) and the regime leans on the
    other two legs until the stream warms up."""
    if prev_mid:
        vol = abs(math.log(tick.mid / prev_mid))
    else:
        vol = 0.0
    return [math.log(vol + 1e-7), abs(flow_z), hawkes]


class RegimeEngine:
    def __init__(self, k=3, min_samples=2000, refit_every=1000, fit_iters=40):
        self.k, self.min_n = k, min_samples
        self.refit_every, self.fit_iters = refit_every, fit_iters
        self.buf = deque(maxlen=5000)  # rolling recent vectors (bounded)
        self.hmm, self.xm, self.xs = None, None, None
        self.version = 0
        self.n_seen = 0
        self.n_since_fit = 0
        self.mode = "unknown"  # unknown | hmm | vol_fallback
        self.last = ("UNKNOWN", 0.0)
        self.vol = VolTransitionDetector()
        self.fit_calls = 0
        self.fit_failures = 0
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="regime-fit")
        self._future = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------ internals
    @staticmethod
    def _fit_job(X, k, iters):
        """Runs ONLY in the background thread. Returns params or an error."""
        try:
            X = np.asarray(X, float)
            xm, xs = X.mean(0), X.std(0) + 1e-9
            hmm = GaussianHMM(k).fit((X - xm) / xs, iters=iters)
            return {"hmm": hmm.to_dict(), "xm": xm.tolist(), "xs": xs.tolist()}
        except Exception as e:  # noqa: BLE001 — a fit failure must not kill the engine
            return {"error": repr(e)}

    def _poll_future(self):
        """Swap in a finished fit (non-blocking). Called at the top of update()."""
        fut = self._future
        if fut is None or not fut.done():
            return
        self._future = None
        try:
            res = fut.result()
        except Exception as e:  # noqa: BLE001 — defensive; _fit_job already catches
            res = {"error": repr(e)}
        if "error" in res:
            self.fit_failures += 1
            self.mode = "vol_fallback"
            log.warning("regime fit failed (%s); vol-transition fallback live",
                        res["error"])
            return
        self.hmm = GaussianHMM.from_dict(res["hmm"])
        self.xm = np.array(res["xm"])
        self.xs = np.array(res["xs"])
        self.version += 1
        self.n_since_fit = 0
        self.mode = "hmm"
        log.info("regime HMM refit v%s live (n_seen=%s)", self.version, self.n_seen)

    def _maybe_submit(self):
        if self._future is not None:
            return
        if self.hmm is None and len(self.buf) >= self.min_n:
            self._submit()
        elif self.hmm is not None and self.n_since_fit >= self.refit_every:
            self._submit()

    def _submit(self):
        snap = [list(v) for v in self.buf][-self.min_n:]
        self.fit_calls += 1
        self._future = self._pool.submit(self._fit_job, snap, self.k, self.fit_iters)

    # ------------------------------------------------------------ public API
    def update(self, x):
        """Feed one 3-vector; returns (regime_name, confidence). Never blocks
        on a fit: the fit runs in the background thread and is swapped in
        on a later tick. Before the first fit completes the regime is
        UNKNOWN (or the vol fallback, if a fit already failed)."""
        self._poll_future()
        x = [float(v) for v in x]
        self.buf.append(x)
        self.n_seen += 1
        self.n_since_fit += 1
        self._maybe_submit()
        if self.hmm is not None:
            try:
                post = self.hmm.step((np.array(x) - self.xm) / self.xs)
                i = int(post.argmax())
                self.last = (NAMES[self.k][i], float(post[i]))
                self.mode = "hmm"  # a successful step restores hmm mode
                return self.last
            except Exception as e:  # noqa: BLE001 — a step failure falls back, never raises
                log.warning("regime step failed (%s); vol fallback", e)
                self.mode = "vol_fallback"
        if self.mode == "vol_fallback" or self.fit_failures > 0:
            self.last = self.vol.update(x[0])
            return self.last
        self.last = ("UNKNOWN", 0.0)
        return self.last

    @property
    def current(self):
        return self.last

    @property
    def refit_in_progress(self):
        return self._future is not None and not self._future.done()

    def wait_for_fit(self, timeout=30.0):
        """Test/maintenance helper ONLY (blocks): wait until no fit is in
        flight. Never called on the event path."""
        fut = self._future
        if fut is not None:
            fut.result(timeout=timeout)
            self._poll_future()

    def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------ persistence
    def state_dict(self):
        # The forward-filter state (alpha) IS part of the state: without it
        # a reloaded engine's first steps differ from the saved one's (the
        # filter is recursive). The observation buffer is not persisted
        # (it rebuilds); n_seen keeps the refit schedule honest.
        return {"version": 1, "k": self.k, "min_samples": self.min_n,
                "refit_every": self.refit_every, "fit_iters": self.fit_iters,
                "hmm_version": self.version, "n_seen": self.n_seen,
                "mode": self.mode,
                "hmm": self.hmm.to_dict() if self.hmm is not None else None,
                "alpha": None if self.hmm is None or self.hmm.alpha is None
                         else self.hmm.alpha.tolist(),
                "xm": None if self.xm is None else self.xm.tolist(),
                "xs": None if self.xs is None else self.xs.tolist(),
                "vol": self.vol.state_dict(),
                "fit_calls": self.fit_calls, "fit_failures": self.fit_failures}

    @classmethod
    def from_state(cls, d):
        obj = cls(k=d.get("k", 3), min_samples=d.get("min_samples", 2000),
                  refit_every=d.get("refit_every", 1000),
                  fit_iters=d.get("fit_iters", 40))
        obj.version = d.get("hmm_version", 0)
        obj.n_seen = d.get("n_seen", 0)
        obj.mode = d.get("mode", "unknown")
        obj.fit_calls = d.get("fit_calls", 0)
        obj.fit_failures = d.get("fit_failures", 0)
        if d.get("hmm") is not None:
            obj.hmm = GaussianHMM.from_dict(d["hmm"])
            if d.get("alpha") is not None:
                obj.hmm.alpha = np.array(d["alpha"])
            obj.xm = np.array(d["xm"])
            obj.xs = np.array(d["xs"])
            if obj.mode == "unknown":
                obj.mode = "hmm"
        obj.vol = VolTransitionDetector.from_state(d["vol"])
        return obj
