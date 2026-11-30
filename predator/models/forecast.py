"""Probabilistic forecasting: triple-barrier labels, online softmax models, ensemble, temperature calibration,
drift detection, reliability monitor (H5), and a champion/challenger registry with versioning and rollback.

Classes: 0 = UP barrier first, 1 = DOWN barrier first, 2 = TIMEOUT (no meaningful move within the horizon).
A new model never replaces the champion silently: promotion requires a paired prequential comparison on
labels neither model had trained on when it predicted them.
"""
from __future__ import annotations
import copy, json, math, os
from collections import deque
from dataclasses import dataclass, field
import numpy as np
from ..research.changepoint import PageHinkley
from ..research.features import FEATURE_NAMES, FEATURE_GROUPS

K = 3
EPS = 1e-9


def softmax(z):
    z = z - z.max(); e = np.exp(z); return e / e.sum()


class Standardizer:
    def __init__(self, d, alpha=0.002):
        self.m = np.zeros(d); self.v = np.ones(d); self.n = 0; self.a = alpha

    def update(self, x):
        self.n += 1; a = max(self.a, 1.0 / self.n)
        d = x - self.m; self.m = self.m + a * d; self.v = (1 - a) * (self.v + a * d * d)

    def apply(self, x):
        return np.clip((x - self.m) / np.sqrt(self.v + 1e-6), -5, 5)


class OnlineSoftmax:
    def __init__(self, d, mask=None, lr=0.0025, l2=1e-3):
        self.d = d; self.W = np.zeros((K, d + 1)); self.m = np.zeros_like(self.W); self.s = np.zeros_like(self.W); self.t = 0
        self.lr = lr; self.l2 = l2; self.mask = np.ones(d) if mask is None else np.asarray(mask, float)
        self.std = Standardizer(d)

    def _x(self, x): return np.r_[self.std.apply(x) * self.mask, 1.0]
    def proba(self, x): return softmax(self.W @ self._x(x))

    def update(self, x, y):
        self.std.update(x); xt = self._x(x); p = softmax(self.W @ xt); g = np.outer(p - np.eye(K)[y], xt) + self.l2 * self.W
        self.t += 1; self.m = 0.9 * self.m + 0.1 * g; self.s = 0.999 * self.s + 0.001 * g * g
        mh = self.m / (1 - 0.9 ** self.t); sh = self.s / (1 - 0.999 ** self.t)
        lr = max(0.0004, self.lr / (1.0 + self.t / 3000.0))   # decaying step: one-sample Adam is noisy
        self.W -= lr * mh / (np.sqrt(sh) + 1e-8)

    def to_dict(self): return {"W": self.W.tolist(), "mask": self.mask.tolist(), "m": self.std.m.tolist(), "v": self.std.v.tolist(), "n": self.std.n}


class PriorModel:
    def __init__(self, alpha=0.002): self.p = np.array([0.25, 0.25, 0.5]); self.a = alpha; self.n = 0
    def proba(self, x=None): return self.p.copy()
    def update(self, x, y):
        self.n += 1; a = max(self.a, 1.0 / self.n); self.p = (1 - a) * self.p + a * np.eye(K)[y]; self.p = np.clip(self.p, 0.01, 1)
        self.p /= self.p.sum()


class SklearnGBM:
    """Experimental: HistGradientBoosting retrained periodically on a rolling buffer (needs scikit-learn)."""
    def __init__(self, d, retrain_every=500, window=6000):
        self.buf_x = deque(maxlen=window); self.buf_y = deque(maxlen=window); self.model = None; self.every = retrain_every; self.n = 0
    def proba(self, x):
        if self.model is None: return np.array([0.25, 0.25, 0.5])
        p = self.model.predict_proba(x[None, :])[0]; out = np.full(K, 1e-3)
        for c, v in zip(self.model.classes_, p): out[int(c)] = v
        return out / out.sum()
    def update(self, x, y):
        self.buf_x.append(x); self.buf_y.append(y); self.n += 1
        if self.n % self.every == 0 and len(set(self.buf_y)) >= 2:
            from sklearn.ensemble import HistGradientBoostingClassifier
            m = HistGradientBoostingClassifier(max_iter=60, max_depth=3, learning_rate=0.08, l2_regularization=1.0, random_state=0)
            m.fit(np.array(self.buf_x), np.array(self.buf_y)); self.model = m


def logloss(p, y): return -math.log(max(p[y], EPS))


class TemperatureCalibrator:
    """p_cal ∝ p^(1/T): fitted on recent (prob, label) pairs by 1-D grid search on NLL."""
    def __init__(self, window=1500, refit_every=100, min_n=150):
        self.T = 1.0; self.buf = deque(maxlen=window); self.every = refit_every; self.min_n = min_n; self.n = 0
    def apply(self, p):
        q = np.power(np.clip(p, EPS, 1), 1.0 / self.T); return q / q.sum()
    def observe(self, p_raw, y):
        self.buf.append((p_raw, y)); self.n += 1
        if len(self.buf) >= self.min_n and self.n % self.every == 0:
            best, bt = 1e18, self.T
            for T in (0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0):
                nll = 0.0
                for p, yy in self.buf:
                    q = np.power(np.clip(p, EPS, 1), 1.0 / T); q /= q.sum(); nll -= math.log(max(q[yy], EPS))
                if nll < best: best, bt = nll, T
            self.T = bt


def ece(probs, ys, bins=10):
    """Expected calibration error of the probability assigned to the UP/DOWN classes pooled (top-label ECE)."""
    if not probs: return None
    conf = np.array([max(p) for p in probs]); hit = np.array([int(np.argmax(p) == y) for p, y in zip(probs, ys)]); n = len(conf); e = 0.0
    for b in range(bins):
        m = (conf >= b / bins) & (conf < (b + 1) / bins + (1e-9 if b == bins - 1 else 0))
        if m.any(): e += m.sum() / n * abs(hit[m].mean() - conf[m].mean())
    return float(e)


class ReliabilityMonitor:
    """H5: predicts when the forecaster is currently unreliable, from its own recent skill, calibration drift and
    a Page-Hinkley alarm on its excess log-loss over the prior baseline. Output in [0,1]."""
    def __init__(self):
        self.skill = 0.0; self.n = 0; self.ph = PageHinkley(delta=0.002, lam=2.0, alpha=0.995); self.hits = deque(maxlen=200); self.alarm = False

    def observe(self, loss_model, loss_prior, p, y):
        self.n += 1; a = max(0.01, 1.0 / self.n); self.skill += a * ((loss_prior - loss_model) - self.skill)
        self.alarm = self.ph.update(loss_model - loss_prior)
        if max(p[0], p[1]) > 0.4: self.hits.append(1.0 if (y == 2 and False) else (1.0 if y == int(np.argmax(p[:2])) else 0.0))
        if self.alarm and self.skill > 0: self.ph.reset()

    def reliability(self):
        if self.n < 50: return 0.0
        r = 1.0 / (1.0 + math.exp(-60.0 * (self.skill + 0.002)))
        if self.alarm: r *= 0.3
        return float(r)


@dataclass
class Prediction:
    probs: np.ndarray; raw: np.ndarray; members: dict; uncertainty: float; reliability: float; version: int; w_bps: float
    sigma_h_bps: float; n_eff: float; tradable: bool; reason: str = ""

    def to_dict(self):
        return {"p_up": float(self.probs[0]), "p_down": float(self.probs[1]), "p_flat": float(self.probs[2]), "uncertainty": self.uncertainty,
                "reliability": self.reliability, "version": self.version, "barrier_bps": self.w_bps, "sigma_h_bps": self.sigma_h_bps,
                "n_eff": self.n_eff, "tradable": self.tradable, "reason": self.reason}


class ModelRegistry:
    def __init__(self, path=None):
        self.path = path; self.versions = []; self.champion_idx = None; self.log = []
        if path: os.makedirs(path, exist_ok=True)

    def promote(self, ensemble_state, metrics, ts, reason):
        v = len(self.versions) + 1; self.versions.append({"version": v, "metrics": metrics, "ts": ts, "reason": reason, "state": ensemble_state})
        prev = self.champion_idx; self.champion_idx = len(self.versions) - 1
        self.log.append({"event": "promote", "version": v, "from": None if prev is None else prev + 1, "ts": ts, "reason": reason, "metrics": metrics})
        self._persist(v); return v

    def rollback(self, ts, reason):
        if self.champion_idx is None or self.champion_idx == 0:
            self.log.append({"event": "rollback_to_none", "ts": ts, "reason": reason}); self.champion_idx = None; return None
        self.champion_idx -= 1; v = self.versions[self.champion_idx]["version"]
        self.log.append({"event": "rollback", "to": v, "ts": ts, "reason": reason}); return v

    def champion(self): return None if self.champion_idx is None else self.versions[self.champion_idx]

    def _persist(self, v):
        if not self.path: return
        e = self.versions[-1]
        with open(os.path.join(self.path, f"model_v{v}.json"), "w") as f:
            json.dump({"version": v, "ts": e["ts"], "reason": e["reason"], "metrics": e["metrics"], "weights": e["state"]["full"].to_dict()}, f)
        with open(os.path.join(self.path, "registry.json"), "w") as f: json.dump({"champion": self.champion()["version"] if self.champion() else None, "log": self.log}, f)


class ForecastEngine:
    """One per symbol."""

    def __init__(self, cfg, disabled_groups=(), registry_path=None, use_gbm=False):
        self.cfg = cfg; d = len(FEATURE_NAMES); self.d = d
        dis = set(n for g in disabled_groups for n in FEATURE_GROUPS.get(g, [])) | {"near_depth_log"}   # absolute USD scale is symbol-specific -> not pooled
        mask = np.array([0.0 if n in dis else 1.0 for n in FEATURE_NAMES])
        micro_names = {"spread_bps", "queue_imb", "depth_imb5", "micro_disp_bps", "tf_imb_10", "tf_imb_60", "ret_10", "ret_60", "vol_ratio"}
        mmask = np.array([1.0 if (n in micro_names and mask[i]) else 0.0 for i, n in enumerate(FEATURE_NAMES)])
        self.live = {"full": OnlineSoftmax(d, mask), "micro": OnlineSoftmax(d, mmask), "prior": PriorModel()}
        if use_gbm:
            try: import sklearn; self.live["gbm"] = SklearnGBM(d)
            except Exception: pass
        self.ens_w = {k: 1.0 / len(self.live) for k in self.live}; self.ens_loss = {k: 1.0 for k in self.live}
        self.champion_models = None; self.calib = TemperatureCalibrator(); self.registry = ModelRegistry(registry_path)
        self.pending = []; self.n_labels = 0; self.rel = ReliabilityMonitor()
        self.cmp_champ = deque(maxlen=400); self.cmp_chal = deque(maxlen=400); self.cmp_prior = deque(maxlen=400); self.since_promo = 0
        self.champ_vs_prior = deque(maxlen=300); self.hit_time = 1.0 * cfg.horizon_s * 0.5; self.recent = deque(maxlen=1500)
        self.promo_margin = 0.002; self.promo_min = 240; self.events = []
        self.stride = max(1, int(round(cfg.horizon_s / 4.0 / cfg.decision_interval_s)))   # thin overlapping labels (~independent)

    # ---- inference ----
    def _mix(self, models, x, weights):
        mem = {k: m.proba(x) for k, m in models.items()}
        p = sum(weights[k] * mem[k] for k in mem); p = p / p.sum()
        return p, mem

    def predict(self, x, meta, ts):
        w_bps = max(self.cfg.barrier_k * meta["sigma_h_bps"], self.cfg.min_barrier_bps)
        if self.champion_models is None:
            p, mem = self._mix(self.live, x, self.ens_w)
            return Prediction(p, p, mem, 1.0, 0.0, 0, w_bps, meta["sigma_h_bps"], 0.0, False, "no validated champion yet")
        cw = self.registry.champion()["state"]
        p_raw, mem = self._mix(self.champion_models, x, cw["weights"]); p = self.calib.apply(p_raw)
        H = -sum(pi * math.log(max(pi, EPS)) for pi in p) / math.log(K)
        dis = float(np.mean([abs(m[0] - m[1] - (p[0] - p[1])) for m in mem.values()]))
        unc = float(min(1.0, 0.7 * H + 0.3 * min(1.0, dis * 4)))
        n_eff = float(len(self.cmp_champ))
        rel = self.rel.reliability()
        tradable = self.n_labels >= self.cfg.warmup_labels
        return Prediction(p, p_raw, mem, unc, rel, self.registry.champion()["version"], w_bps, meta["sigma_h_bps"], n_eff, tradable,
                          "" if tradable else "warm-up")

    def live_predict(self, x):
        return self._mix(self.live, x, self.ens_w)[0]

    # ---- labels ----
    def register(self, ts, x, mid, w_bps, pred, live_p, symbol="*"):
        self.pending.append({"symbol": symbol, "ts": ts, "x": x, "mid": mid, "w": w_bps / 1e4, "pred": pred, "live_p": live_p, "hi": 0.0, "lo": 0.0})

    def resolve(self, ts, mid_path_hi, mid_path_lo, last_mid, symbol=None):
        """mid_path_hi/lo: max/min mid since previous call (bar resolution). Returns resolved samples."""
        done = []; keep = []
        for pd in self.pending:
            if symbol is not None and pd.get("symbol") != symbol: keep.append(pd); continue
            r_hi = mid_path_hi / pd["mid"] - 1 if mid_path_hi else 0; r_lo = mid_path_lo / pd["mid"] - 1 if mid_path_lo else 0
            up, dn = r_hi >= pd["w"], r_lo <= -pd["w"]; age = ts - pd["ts"]
            if up and dn: y = 0 if (last_mid / pd["mid"] - 1) >= 0 else 1   # both in the same bar: resolve by last move
            elif up: y = 0
            elif dn: y = 1
            elif age >= self.cfg.horizon_s: y = 2
            else: keep.append(pd); continue
            done.append((pd, y, age))
        self.pending = keep
        for pd, y, age in done: self._learn(pd, y, age, ts)
        return done

    def _learn(self, pd, y, age, ts):
        x = pd["x"]; self.n_labels += 1
        # prequential losses (predictions were made before this label existed)
        loss_prior_pred = logloss(self.live["prior"].proba(), y)
        mem_live = {k: m.proba(x) for k, m in self.live.items()}      # live models haven't seen y yet
        for k, p in mem_live.items(): self.ens_loss[k] = 0.997 * self.ens_loss[k] + 0.003 * logloss(p, y)
        ws = {k: math.exp(-30.0 * (self.ens_loss[k] - min(self.ens_loss.values()))) for k in self.ens_loss}; z = sum(ws.values()); self.ens_w = {k: v / z for k, v in ws.items()}
        p_live = pd["live_p"]; l_live = logloss(p_live, y)
        thin = (self.n_labels % self.stride == 0)
        if thin: self.cmp_chal.append(l_live); self.cmp_prior.append(loss_prior_pred)
        pred = pd["pred"]
        if self.champion_models is not None and pred is not None and pred.version > 0:
            l_ch = logloss(pred.raw, y)
            self.calib.observe(pred.raw, y); self.rel.observe(logloss(pred.probs, y), loss_prior_pred, pred.probs, y)
            self.recent.append((pred.probs.copy(), y, pred.version))
            if thin: self.cmp_champ.append(l_ch); self.since_promo += 1; self.champ_vs_prior.append(loss_prior_pred - l_ch)
        if y != 2: self.hit_time = 0.95 * self.hit_time + 0.05 * age
        for m in self.live.values(): m.update(x, y)
        self._maybe_promote(ts); self._maybe_rollback(ts)

    # ---- champion / challenger ----
    def _paired(self, a, b):
        a, b = np.array(a), np.array(b); n = min(len(a), len(b))
        if n < 30: return 0.0, 0.0, n
        d = (a[-n:] - b[-n:]); m = d.mean(); se = d.std(ddof=1) / math.sqrt(n) * math.sqrt(2.0) + 1e-12   # x sqrt(2): residual overlap inflation
        return float(m), float(m / se), n

    def _maybe_promote(self, ts):
        if self.n_labels % self.stride or len(self.cmp_chal) % 10: return
        n = min(len(self.cmp_chal), len(self.cmp_prior))
        if n < self.promo_min: return
        d_prior, t_prior, _ = self._paired(self.cmp_prior, self.cmp_chal)    # >0 => challenger beats prior baseline
        champ = self.registry.champion()
        if champ is None:
            ok = d_prior > self.promo_margin and t_prior > 2.0; reason = f"first champion: beats prior baseline Δ={d_prior:.4f} t={t_prior:.2f} n={n}"
        else:
            m = min(len(self.cmp_champ), len(self.cmp_chal))
            if len(self.cmp_champ) < self.promo_min or self.since_promo < self.promo_min: return
            d, t, _ = self._paired(self.cmp_champ, self.cmp_chal)           # >0 => challenger better than champion
            ok = d > self.promo_margin and t > 2.5 and d_prior > 0; reason = f"challenger beats champion v{champ['version']} Δ={d:.4f} t={t:.2f} n={m}"
        if ok:
            state = {"weights": dict(self.ens_w), **{k: copy.deepcopy(m) for k, m in self.live.items()}}
            self.champion_models = {k: state[k] for k in self.live}
            v = self.registry.promote({**state}, {"delta_vs_prior": d_prior, "t": t_prior, "n": n, "labels": self.n_labels}, ts, reason)
            self.events.append(("promote", v, reason)); self.since_promo = 0; self.cmp_champ.clear(); self.champ_vs_prior.clear()
            self.rel = ReliabilityMonitor(); self.calib = TemperatureCalibrator()

    def _maybe_rollback(self, ts):
        if self.champion_models is None or len(self.champ_vs_prior) < 120: return
        d = np.array(self.champ_vs_prior); m = d.mean(); se = d.std(ddof=1) / math.sqrt(len(d)) * math.sqrt(2.0) + 1e-12
        if m < -0.004 and m / se < -2.5:   # champion significantly WORSE than a class-prior baseline
            v = self.registry.rollback(ts, f"champion worse than prior: Δ={m:.4f}")
            self.events.append(("rollback", v, f"champion worse than prior Δ={m:.4f}")); self.champ_vs_prior.clear(); self.since_promo = 0; self.cmp_champ.clear()
            c = self.registry.champion()
            self.champion_models = None if c is None else {k: c["state"][k] for k in self.live}
            self.rel = ReliabilityMonitor(); self.calib = TemperatureCalibrator()

    def diagnostics(self):
        c = self.registry.champion()
        e = ece([p for p, _, _ in self.recent], [y for _, y, _ in self.recent]) if self.recent else None
        bs = float(np.mean([sum((p[i] - (1.0 if y == i else 0.0)) ** 2 for i in range(K)) for p, y, _ in self.recent])) if self.recent else None
        return {"labels": self.n_labels, "champion": None if c is None else c["version"], "calib_T": self.calib.T, "ece": e, "brier": bs,
                "reliability": self.rel.reliability(), "skill_vs_prior": self.rel.skill, "ph_alarm": self.rel.alarm, "ens_w": self.ens_w,
                "registry_log": self.registry.log[-5:]}
