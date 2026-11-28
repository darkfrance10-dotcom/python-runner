"""LPI v1 (Stage 2): online features from flow, price response and book
imbalance, plus an online logistic model trained ONLY on labels that have
matured (no leakage) — extended from the Claude delivery (LPI v0).

Changes vs v0 (each with its evidence, see AUDIT.md Stage 2):
- CALIBRATION (audit F-04): a Platt calibrator (``calibration.Platt``) maps
  the raw logit output to a calibrated probability. The pending queue stores
  the RAW output at forecast time and the calibrator trains on that raw
  value only — calibrated outputs are never fed back. ``step`` returns the
  calibrated probability; ``model.p(x)`` stays raw.
- WARM-UP: the cold model (p ~ 0.5) used to burn the Survivor daily-loss
  budget on coin-flip trades (measured: halt latched at tick 127 of the
  train run, 5 trades total). Two fixes: (1) a learning-rate schedule —
  lr starts high (``lr_warm``) and decays to ``lr_base`` — so the model is
  informative after a few hundred labels instead of thousands; (2) an
  explicit warm-up gate — ``warmed_up`` is False until ``warmup_labels``
  labels have matured, and ``backtest.run`` observes only (no trades)
  until then. The gate is a property of the LPI, not of the caller.
- EXPERIMENTAL FEATURES (at most two, each ablated in ``ablation.py``):
  ``use_hawkes`` adds a Hawkes-style excitation feature — the log ratio of
  exponential-kernel buy/sell arrival intensities on per-tick volumes
  (beta = 1/20 ticks memory). Hypothesis: clustered aggressive buying
  (excitation) precedes continuation; the windowed flow sums miss clustering.
  KEPT: OOS calibrated Brier skill +0.1334 vs base +0.1185 on synthetic
  (margin +0.0149, above the pre-set 0.01 bar) — default ON.
  ``use_cusum`` adds a CUSUM change-point feature on the flow z-score —
  signed distance to the change-point threshold, in [-1, 1]. Hypothesis:
  abrupt flow-regime shifts precede directional moves.
  REJECTED: OOS calibrated skill +0.1238 vs base +0.1185 (margin +0.0053,
  below the bar); incremental over +hawkes +0.0088, also below the bar —
  default OFF, code kept for a real-data re-test in Stage 10.
  Both measured by ``ablation.ablate`` on SYNTHETIC data (planted edge);
  see AUDIT.md Stage 2 for the full table.
- PER-SYMBOL: one LPI instance per symbol. Every normalizer (EWZ) and the
  logit live in the instance, so no state is shared across symbols and
  features are scale-free (z-scores) — a 20x notional difference between
  BTC and ETH does not change the predictions (tested).
- EVALUATION: every matured label is appended to ``resolved`` as
  (raw_p, cal_p, y); ``brier_skill`` reports Brier(raw), Brier(cal) and
  Brier skill vs the empirical base rate on the resolved set.
- PERSISTENCE: ``state_dict`` / ``from_state`` cover the logit, both EWZ
  normalizers, the calibrator, the Hawkes/CUSUM state, the counters, the
  ``resolved`` matured-label history and the ``pending`` in-flight
  forecasts (audit F-03; Stage 8: ``resolved`` and ``pending`` are both
  saved so a relayed run's skill table — and report — equals an
  uninterrupted run's; Stage 3's "pending is transient" is superseded).

Feature definitions (all causal — computed only from ticks with ts <= t):
  [0] flow   — z-score of the windowed net aggressive flow (buy - sell vol).
  [1] ret    — z-score of the log mid return over the window.
  [2] imb    — (bid depth - ask depth) / (bid depth + ask depth), top of book.
  [3] flow-ret — flow not explained by price (flow z minus return z).
  [4] hawkes — log((lam_buy + eps) / (lam_sell + eps)), clipped to [-5, 5],
               lam = exponential-kernel intensity on per-tick volumes.
  [5] cusum  — signed CUSUM distance to threshold on the flow z-score.
"""
import math
from collections import deque

from .calibration import Platt


class EWZ:
    """Exponentially-weighted z-score normalizer.

    Scale-relative initialization: the FIRST observation sets the mean and
    the variance scale (v = x^2), so the normalizer is meaningful from the
    start for any notional scale. (v0 = 1.0 absolute used to distort early
    z-scores differently per symbol scale — measured: BTC-scale vs ETH-scale
    predictions differed by up to 1e-4 for the first ~100 ticks because
    v_a - 400*v_b decayed only as (1-a)^n. With scale-relative init the
    same comparison agrees to ~1e-11.)
    """

    def __init__(self, a=0.01, v0=None):
        self.a, self.m, self.v, self.n = a, 0.0, 1.0, 0
        # v0: prior variance scale for the FIRST observation. Default
        # (None) is scale-relative init (v = x^2 — the first value sets the
        # scale). That is right when variation ~ level (flow, returns) but
        # wrong when variation >> level: a funding rate levels at ~1e-4
        # while varying by ~1e-3, so scale-relative init underestimates the
        # variance 100x and the first ~100 z-scores explode to ±10-50
        # (measured: it destroyed the very_short head in the Stage 3
        # perps ablation, +0.22 -> -0.04). Pass v0 when the variation scale
        # is known a priori (perps features in core/perps.py).
        self.v0 = v0

    def z(self, x):
        self.n += 1
        if self.n == 1:
            self.m = x
            self.v = self.v0 if self.v0 is not None else max(x * x, 1e-12)
            return 0.0
        d = x - self.m
        self.m += self.a * d
        self.v = (1 - self.a) * (self.v + self.a * d * d)
        return d / math.sqrt(self.v + 1e-12) if self.n > 50 else 0.0

    def state_dict(self):
        return {"a": self.a, "m": self.m, "v": self.v, "n": self.n,
                "v0": self.v0}

    @classmethod
    def from_state(cls, d):
        obj = cls(a=d["a"], v0=d.get("v0"))
        obj.m, obj.v, obj.n = d["m"], d["v"], d["n"]
        return obj


class OnlineLogit:
    """Online logistic regression with a warm-up learning-rate schedule.

    Update rule: plain SGD on the log-loss, ``lr`` effective per update:
    ``lr_eff = lr_base + (lr_warm - lr_base) * exp(-n_updates / warmup_tau)``.
    The model starts at p = 0.5 (w = 0, b = 0); the high early rate moves it
    off the prior in a few hundred labels instead of a few thousand, after
    which the rate decays to the stable base rate. ``n_updates`` counts
    matured labels learned from (the warm-up clock).
    """

    def __init__(self, k, lr=0.02, l2=1e-4, lr_warm=0.10, warmup_tau=300.0,
                 fit_intercept=True):
        self.w, self.b = [0.0] * k, 0.0
        self.lr, self.l2 = lr, l2
        self.lr_warm, self.warmup_tau = lr_warm, warmup_tau
        self.n_updates = 0
        # Stage 3: when False the intercept stays 0 and the model learns
        # only the CONDITIONAL signal (features are z-scored, mean ~0, so
        # b=0 means "neutral features -> p=0.5"). The base rate is then the
        # Platt calibrator's job (it refits on a rolling window and tracks
        # drift). A learned intercept memorizes the training window's base
        # rate — harmless at h=30 where the base rate is stable (~0.51),
        # fatal at h>=300 where the random-walk level trends and the base
        # rate swings 0.1-0.6 across windows (measured: frozen h=300 bias
        # -2.36 on a train base ~0.1 destroys OOS skill, -0.52 raw).
        self.fit_intercept = fit_intercept

    def lr_eff(self):
        return self.lr + (self.lr_warm - self.lr) * math.exp(
            -self.n_updates / self.warmup_tau)

    def p(self, x):
        s = self.b + sum(w * v for w, v in zip(self.w, x))
        return 1 / (1 + math.exp(-max(-30, min(30, s))))

    def update(self, x, y):
        lr = self.lr_eff()
        g = self.p(x) - y
        self.w = [w - lr * (g * v + self.l2 * w) for w, v in zip(self.w, x)]
        if self.fit_intercept:
            self.b -= lr * g
        self.n_updates += 1

    def state_dict(self):
        return {"w": list(self.w), "b": self.b, "lr": self.lr,
                "l2": self.l2, "lr_warm": self.lr_warm,
                "warmup_tau": self.warmup_tau, "n_updates": self.n_updates,
                "fit_intercept": self.fit_intercept}

    @classmethod
    def from_state(cls, d):
        obj = cls(len(d["w"]), lr=d["lr"], l2=d["l2"],
                  lr_warm=d["lr_warm"], warmup_tau=d["warmup_tau"],
                  fit_intercept=d.get("fit_intercept", True))
        obj.w, obj.b = list(d["w"]), d["b"]
        obj.n_updates = d["n_updates"]
        return obj


class HawkesFlow:
    """Exponential-kernel buy/sell arrival intensities on per-tick volumes.

    lam_side(t) = lam_side(t-1) * exp(-beta) + vol_side(t), one tick = one
    time unit. beta = 0.05 gives ~20-tick memory. The feature is the log
    intensity ratio; it captures clustering (a burst of buys raises lam_buy
    for ~20 ticks) that a fixed-window sum cannot see.
    """

    def __init__(self, beta=0.05):
        self.beta, self.lam_b, self.lam_s = beta, 0.0, 0.0

    def update(self, buy_vol, sell_vol):
        d = math.exp(-self.beta)
        self.lam_b = self.lam_b * d + max(0.0, buy_vol)
        self.lam_s = self.lam_s * d + max(0.0, sell_vol)
        return max(-5.0, min(5.0, math.log((self.lam_b + 1e-9) / (self.lam_s + 1e-9))))

    def state_dict(self):
        return {"beta": self.beta, "lam_b": self.lam_b, "lam_s": self.lam_s}

    @classmethod
    def from_state(cls, d):
        obj = cls(beta=d["beta"])
        obj.lam_b, obj.lam_s = d["lam_b"], d["lam_s"]
        return obj


class CusumFlow:
    """Online two-sided CUSUM on the flow z-score.

    S+ = max(0, S+ + z - k), S- = min(0, S- + z + k); a change point fires
    when |S| > h and the statistic resets. The feature is the signed
    distance to the threshold, in [-1, 1]: +1 means an upward flow-regime
    shift is imminent/confirmed, -1 a downward one.
    """

    def __init__(self, k=0.5, h=5.0):
        self.k, self.h = k, h
        self.s_pos, self.s_neg = 0.0, 0.0
        self.n_fires = 0

    def update(self, z):
        self.s_pos = max(0.0, self.s_pos + z - self.k)
        self.s_neg = min(0.0, self.s_neg + z + self.k)
        if self.s_pos > self.h or self.s_neg < -self.h:
            self.n_fires += 1
            self.s_pos, self.s_neg = 0.0, 0.0
        return max(-1.0, min(1.0, self.s_pos / self.h + self.s_neg / self.h))

    def state_dict(self):
        return {"k": self.k, "h": self.h, "s_pos": self.s_pos,
                "s_neg": self.s_neg, "n_fires": self.n_fires}

    @classmethod
    def from_state(cls, d):
        obj = cls(k=d["k"], h=d["h"])
        obj.s_pos, obj.s_neg, obj.n_fires = d["s_pos"], d["s_neg"], d["n_fires"]
        return obj


class LPI:
    NF_BASE = 4
    NF_PERPS = 4  # Stage 3: funding_z, oi_chg, liq_flow, divergence (core/perps.py)

    def __init__(self, horizon=30, window=10, learn=True, warmup_labels=500,
                 use_hawkes=True, use_cusum=False, use_perps=False,
                 fit_intercept=True, lr=0.02, lr_warm=0.10, l2=1e-4,
                 platt_intercept=True):
        self.h, self.win, self.learn = horizon, window, learn
        self.warmup_labels = warmup_labels
        self.use_hawkes, self.use_cusum = use_hawkes, use_cusum
        self.use_perps = use_perps
        self.fit_intercept = fit_intercept
        self.mids, self.flows = deque(maxlen=window + 1), deque(maxlen=window)
        self.zf, self.zr = EWZ(), EWZ()
        self.hawkes = HawkesFlow() if use_hawkes else None
        self.cusum = CusumFlow() if use_cusum else None
        self.model = OnlineLogit(self.n_features, lr=lr, l2=l2,
                                 lr_warm=lr_warm, fit_intercept=fit_intercept)
        self.cal = Platt(fit_intercept=platt_intercept)
        # pending: (ts, x, raw_p, mid) — raw_p stored at forecast time so the
        # calibrator trains on the raw output, never on its own output (F-04).
        self.pending = deque()
        self.resolved = deque(maxlen=5000)  # (raw_p, cal_p, y) at maturation
        self.n_learned = 0  # matured labels learned from (warm-up clock)
        self.hist_mid = {}
        # Stage 3: last forecast inputs (for prediction evidence) and a drain
        # of newly matured labels (raw, cal, y, ret_bps) for the calibration
        # monitor / expected-move tracker. Draining is optional; if nobody
        # drains, the deque is capped and old entries drop (diagnostics only).
        self.last_x, self.last_raw, self.last_mid = None, None, None
        self._newly = deque(maxlen=5000)

    @property
    def n_features(self):
        return (self.NF_BASE + (1 if self.use_hawkes else 0)
                + (1 if self.use_cusum else 0)
                + (self.NF_PERPS if self.use_perps else 0))

    @property
    def feature_names(self):
        names = ["flow", "ret", "imb", "flow-ret"]
        if self.use_hawkes:
            names.append("hawkes")
        if self.use_cusum:
            names.append("cusum")
        if self.use_perps:
            names += ["funding_z", "oi_chg", "liq_flow", "divergence"]
        return names

    def drain_matured(self):
        """Return newly matured labels since the last drain, oldest first.

        Each entry is (raw_p, cal_p, y, ret_bps) where ret_bps is the
        realized log-return over the horizon in basis points. Empty list
        when nothing matured. The ``resolved`` deque is untouched.
        """
        out = list(self._newly)
        self._newly.clear()
        return out

    @property
    def warmed_up(self):
        """Warm-up gate: False until warmup_labels labels have matured.

        Before this point the model is still near its p = 0.5 prior and its
        outputs are noise; the backtest observes only and places no trades.
        """
        return self.n_learned >= self.warmup_labels

    def features(self, t, perps_vec=None):
        bd = sum(q for _, q in t.bids)
        ad = sum(q for _, q in t.asks)
        self.mids.append(t.mid)
        self.flows.append(t.buy_vol - t.sell_vol)
        if len(self.mids) <= self.win:
            return None
        flow = self.zf.z(sum(self.flows))
        ret = self.zr.z(math.log(self.mids[-1] / self.mids[0]))
        x = [flow, ret, (bd - ad) / (bd + ad), flow - ret]
        if self.hawkes is not None:
            x.append(self.hawkes.update(t.buy_vol, t.sell_vol))
        if self.cusum is not None:
            x.append(self.cusum.update(flow))
        if self.use_perps:
            # Perps features arrive precomputed (shared PerpsState, cached
            # per tick so 4 heads do not advance the normalizers 4x).
            # No perps data -> zeros: the head degrades to the base features
            # and the caller reports perps as unavailable (never faked).
            x += list(perps_vec) if perps_vec is not None else [0.0] * self.NF_PERPS
        return x

    def step(self, t, perps_vec=None):
        """Returns the CALIBRATED p_up or None. Learns only from labels matured at t."""
        while self.pending and t.ts - self.pending[0][0] >= self.h:
            _, x0, raw0, m0 = self.pending.popleft()
            y = 1.0 if t.mid > m0 else 0.0
            ret_bps = math.log(t.mid / m0) * 1e4
            if self.learn:
                was_warm = self.warmed_up
                self.model.update(x0, y)
                self.n_learned += 1
                # Calibrator trains on the RAW output stored at forecast time.
                # Frozen (learn=False) means frozen everywhere: the calibrator
                # must not keep adapting on test labels, or the OOS score is
                # online adaptation, not out-of-sample performance.
                # Stage 3: the calibrator is fed ONLY after warm-up, and the
                # buffer is cleared at the warm-up crossing. Pre-warmup
                # outputs come from the (near-)untrained model — a different
                # model vintage — and a Platt map fit on them is stale for
                # the converged model (measured at h=300: train-fitted
                # (a=0.44, b=0.53) vs test-refit (a=0.97, b=0.00); the stale
                # map turned test skill_cal -0.08 while skill_raw was +0.03).
                if self.warmed_up:
                    if not was_warm:
                        self.cal.buf.clear()
                        self.cal.n_raw = 0
                    self.cal.add_raw(raw0, y)
            # NOTE: cal_p is apply() AFTER any refit, exactly as in Stage 2
            # (keeps Stage 2 ablation numbers comparable); the calibrator
            # still trains only on the stored RAW output.
            cal0 = self.cal.apply(raw0)
            self.resolved.append((raw0, cal0, y))
            self._newly.append((raw0, cal0, y, ret_bps))
        x = self.features(t, perps_vec)
        if x is None:
            return None
        raw = self.model.p(x)
        self.last_x, self.last_raw, self.last_mid = x, raw, t.mid
        self.pending.append((t.ts, x, raw, t.mid))
        return self.cal.apply(raw)

    def brier_skill(self):
        """Brier(raw), Brier(calibrated), skill vs the empirical base rate.

        Returns None when fewer than 30 labels have resolved. Skill > 0
        means the model beats predicting the base rate on the resolved set.
        """
        if len(self.resolved) < 30:
            return None
        ybar = sum(y for _, _, y in self.resolved) / len(self.resolved)
        br_raw = sum((p - y) ** 2 for p, _, y in self.resolved) / len(self.resolved)
        br_cal = sum((p - y) ** 2 for _, p, y in self.resolved) / len(self.resolved)
        br_base = sum((ybar - y) ** 2 for _, _, y in self.resolved) / len(self.resolved)
        skill_raw = 1 - br_raw / br_base if br_base > 0 else 0.0
        skill_cal = 1 - br_cal / br_base if br_base > 0 else 0.0
        return {"n": len(self.resolved), "base_rate": ybar,
                "brier_raw": br_raw, "brier_cal": br_cal,
                "skill_raw": skill_raw, "skill_cal": skill_cal}

    # ------------------------------------------------------------- persistence
    def state_dict(self):
        # The rolling windows are part of the state: features() sums them,
        # so a restored LPI without them would mispredict for the first
        # `window` ticks and its EWZ normalizers would then diverge.
        # `resolved` (matured labels) is saved too: brier_skill() reads it,
        # so without it the skill table restarts at n=0 after a relay and
        # a relayed run's report diverges from an uninterrupted run (Stage 8
        # relay proof). `pending` (in-flight forecasts) is saved as well,
        # for the same reason: without it the labels maturing just after a
        # relay boundary are lost and the skill table comes back short by
        # exactly the horizon (measured: very_short n=60 vs 90). Stage 3
        # called pending "transient by design"; Stage 8's relay-exactness
        # supersedes that — the loss was bounded but the report was not
        # identical. Both deques are bounded (pending <= horizon entries
        # per head, resolved <= 5000) so the payload stays small.
        return {"version": 1, "horizon": self.h, "window": self.win,
                "warmup_labels": self.warmup_labels,
                "use_hawkes": self.use_hawkes, "use_cusum": self.use_cusum,
                "use_perps": self.use_perps,
                "fit_intercept": self.fit_intercept,
                "n_learned": self.n_learned,
                "mids": list(self.mids), "flows": list(self.flows),
                "resolved": [list(t) for t in self.resolved],
                "pending": [[ts, list(x), raw, mid]
                            for ts, x, raw, mid in self.pending],
                "model": self.model.state_dict(),
                "zf": self.zf.state_dict(), "zr": self.zr.state_dict(),
                "cal": self.cal.state_dict(),
                "hawkes": self.hawkes.state_dict() if self.hawkes else None,
                "cusum": self.cusum.state_dict() if self.cusum else None}

    @classmethod
    def from_state(cls, d):
        obj = cls(horizon=d["horizon"], window=d["window"], learn=True,
                  warmup_labels=d["warmup_labels"],
                  use_hawkes=d["use_hawkes"], use_cusum=d["use_cusum"],
                  use_perps=d.get("use_perps", False),
                  fit_intercept=d.get("fit_intercept", True))
        obj.n_learned = d["n_learned"]
        obj.mids = deque(d.get("mids", []), maxlen=obj.win + 1)
        obj.flows = deque(d.get("flows", []), maxlen=obj.win)
        obj.resolved = deque(
            [tuple(float(v) for v in t) for t in d.get("resolved", [])],
            maxlen=5000)
        obj.pending = deque(
            [(float(ts), [float(v) for v in x], float(raw), float(mid))
             for ts, x, raw, mid in d.get("pending", [])])
        obj.model = OnlineLogit.from_state(d["model"])
        obj.zf = EWZ.from_state(d["zf"])
        obj.zr = EWZ.from_state(d["zr"])
        obj.cal = Platt.from_state(d["cal"])
        obj.hawkes = HawkesFlow.from_state(d["hawkes"]) if d["hawkes"] else None
        obj.cusum = CusumFlow.from_state(d["cusum"]) if d["cusum"] else None
        return obj
