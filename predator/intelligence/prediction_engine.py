"""Independent probabilistic forecasters + prediction log + calibration + skill vs a naive baseline.

Every forecast is logged and later resolved against the realized mid (label uses ONLY data after the horizon).
Models are trusted only after beating the baseline Brier score out-of-sample. Calibrators update only if
they improve log-loss on a held-out slice (no unvalidated updates)."""
import math, sqlite3
from collections import deque
from dataclasses import dataclass, field
import numpy as np


def sig(x):
    return 1 / (1 + math.exp(-max(-30, min(30, x))))


def logit(p):
    p = max(1e-6, min(1 - 1e-6, p))
    return math.log(p / (1 - p))


@dataclass
class Forecast:
    model: str
    horizon: int
    p_up: float
    p_down: float
    exp_ret_bps: float
    confidence: float
    meta: dict = field(default_factory=dict)

    @property
    def p_flat(self):
        return max(0.0, 1 - self.p_up - self.p_down)


class OnlineLogit:
    def __init__(self, d, lr=0.02, l2=1e-4, bias0=-1.7):
        self.w, self.b, self.n = np.zeros(d), bias0, 0
        self.mean, self.m2, self.lr, self.l2 = np.zeros(d), np.zeros(d), lr, l2

    def _z(self, x):
        if self.n < 30:
            return np.zeros_like(self.mean)
        return np.clip((x - self.mean) / (np.sqrt(self.m2 / self.n) + 1e-6), -5, 5)

    def predict(self, x):
        return sig(float(self.w @ self._z(x)) + self.b)

    def learn(self, x, y):
        z = self._z(x)
        g = sig(float(self.w @ z) + self.b) - y
        self.w -= self.lr * (g * z + self.l2 * self.w)
        self.b -= self.lr * g
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)


class BaselineModel:
    """Naive shadow model: long-memory class base rates (cumulative, window capped at 5000 samples).
    Deliberately NOT fast-adapting, so it cannot chase noise and make weak models look good."""
    name = "base"

    def __init__(self, h):
        self.h, self.n_up, self.n_dn, self.n = h, 1.5, 1.5, 10.0     # prior 0.15 with weight 10

    def forecast(self, f, x):
        return Forecast(self.name, self.h, self.n_up / self.n, self.n_dn / self.n, 0.0, 0.0)

    def learn(self, x, outcome, ret_bps, theta):
        if self.n >= 5000:
            k = 1 - 1 / 5000
            self.n_up, self.n_dn, self.n = self.n_up * k, self.n_dn * k, self.n * k
        self.n_up += outcome == "up"
        self.n_dn += outcome == "down"
        self.n += 1


class OFIModel:
    """Online logistic heads on order-flow/microstructure features (the 'simple strong baseline')."""
    name = "ofi"
    KEYS = ["ofi_norm", "trade_imb", "depth_imb", "micro_dev_bps", "flicker"]   # no price-level-dependent features

    def __init__(self, h):
        self.h = h
        self.up, self.dn = OnlineLogit(len(self.KEYS)), OnlineLogit(len(self.KEYS))
        self.mv_up = self.mv_dn = 10.0

    def vec(self, f):
        return np.array([f[k] for k in self.KEYS], float)

    def forecast(self, f, x):
        pu, pd = self.up.predict(x), self.dn.predict(x)
        s = pu + pd
        if s > 0.98:
            pu, pd = pu * 0.98 / s, pd * 0.98 / s
        return Forecast(self.name, self.h, pu, pd, pu * self.mv_up - pd * self.mv_dn, self.up.n / (self.up.n + 300))

    def learn(self, x, outcome, ret_bps, theta):
        self.up.learn(x, float(outcome == "up"))
        self.dn.learn(x, float(outcome == "down"))
        if outcome == "up":
            self.mv_up = 0.95 * self.mv_up + 0.05 * abs(ret_bps)
        elif outcome == "down":
            self.mv_dn = 0.95 * self.mv_dn + 0.05 * abs(ret_bps)


class ForcedFlowModel:
    """Forced-flow priors: crowded funding/OI + liquidation bursts + fragile book -> cascade risk, then exhaustion reversion.
    Weights are hand-set PRIORS (unvalidated). Their value is decided only by the skill gate vs baseline."""
    name = "forced"

    def __init__(self, h):
        self.h = h

    def forecast(self, f, x):
        lsr, fz, hn, fl = min(f["liq_sell_ratio"], 6), f["funding_z"], f["hawkes_n"], f["flicker"]
        z_cas = (-2.5 + 0.8 * lsr + 2.0 * max(hn - 0.5, 0) / 0.45 + 1.5 * min(fl * 10, 2)
                 + 0.5 * max(fz, 0) + 30 * max(f["oi_chg_5m"], 0))
        p_cas = sig(z_cas)
        selling = f["ofi_norm"] < 0 and f["trade_imb"] < 0
        exhausted = f["liq_sell_ratio"] > 2.5 and f["ofi_norm"] > 0 and f["trade_imb"] > 0
        up_l = logit(0.15) + (1.2 if exhausted else 0) + 0.3 * max(-fz, 0)
        dn_l = logit(0.15) + 1.0 * p_cas * (1.5 if selling else 0.5)
        pu, pd = sig(up_l), sig(dn_l)
        return Forecast(self.name, self.h, pu, pd, (pu - pd) * 12.0, 0.3,
                        {"p_cascade": p_cas, "exhausted": exhausted, "selling": selling})

    def learn(self, *a):
        pass


class Platt:
    """Platt scaling with held-out acceptance test."""
    def __init__(self):
        self.a, self.b, self.version, self.buf = 1.0, 0.0, 0, deque(maxlen=3000)

    def apply(self, p):
        return sig(self.a * logit(p) + self.b)

    @staticmethod
    def _ll(a, b, z, y):
        p = np.clip(1 / (1 + np.exp(-(a * z + b))), 1e-6, 1 - 1e-6)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())

    def add(self, p, y):
        self.buf.append((logit(p), y))
        if len(self.buf) >= 300 and len(self.buf) % 100 == 0:
            self.refit()

    def refit(self):
        z, y = map(np.array, zip(*self.buf))
        cut = int(len(z) * 0.7)
        a, b = self.a, self.b
        for _ in range(300):
            p = 1 / (1 + np.exp(-(a * z[:cut] + b)))
            a -= 0.05 * (((p - y[:cut]) * z[:cut]).mean() + 1e-3 * (a - 1))
            b -= 0.05 * (p - y[:cut]).mean()
        if self._ll(a, b, z[cut:], y[cut:]) < self._ll(self.a, self.b, z[cut:], y[cut:]) - 1e-4:
            self.a, self.b, self.version = a, b, self.version + 1


class PredictionEngine:
    def __init__(self, horizons=(60, 300), db_path=":memory:", min_move_bps=5.0, forecast_every=10.0, skill_window=3000):
        self.horizons, self.min_move, self.every = tuple(horizons), min_move_bps, forecast_every
        self.models = {h: {"ofi": OFIModel(h), "forced": ForcedFlowModel(h), "base": BaselineModel(h)} for h in horizons}
        self.cal = {(h, n, hd): Platt() for h in horizons for n in ("ofi", "forced") for hd in ("up", "down")}
        self.pairs = {(h, n): deque(maxlen=skill_window) for h in horizons for n in ("ofi", "forced")}   # (model brier, baseline brier)
        self.pending, self.last_log = [], {}
        self.db = sqlite3.connect(db_path)
        self.db.execute("""CREATE TABLE IF NOT EXISTS predictions(ts REAL, sym TEXT, h INT, model TEXT, p_up REAL, p_down REAL,
            theta REAL, resolved_ts REAL, ret_bps REAL, outcome TEXT, brier REAL, regime TEXT)""")
        self.n_resolved = 0

    def forecast(self, f, now, regime="UNKNOWN"):
        out = {}
        for h in self.horizons:
            out[h] = {}
            for name, m in self.models[h].items():
                x = m.vec(f) if name == "ofi" else None
                fc = m.forecast(f, x)
                if name in ("ofi", "forced"):                      # calibrated view (identity until validated)
                    fc.meta["raw_p_up"] = fc.p_up
                    fc.p_up = self.cal[(h, name, "up")].apply(fc.p_up)
                    fc.p_down = self.cal[(h, name, "down")].apply(fc.p_down)
                out[h][name] = fc
        if now - self.last_log.get(f["sym"], -1e18) >= self.every:   # log on a schedule (limits label overlap)
            self.last_log[f["sym"]] = now
            for h in self.horizons:
                theta = max(self.min_move, 0.5 * f["vol_1s"] * math.sqrt(h) * 1e4)
                xs = {n: (m.vec(f) if n == "ofi" else None) for n, m in self.models[h].items()}
                self.pending.append({"due": now + h, "ts": now, "sym": f["sym"], "h": h, "mid0": f["mid"], "theta": theta,
                                     "x": xs, "fc": dict(out[h]), "regime": regime})
        return out

    def resolve(self, now, mids):
        keep, done = [], []
        for p in self.pending:
            (done if now >= p["due"] and p["sym"] in mids else keep).append(p)
        self.pending = keep
        for p in done:
            ret = (mids[p["sym"]] / p["mid0"] - 1) * 1e4
            oc = "up" if ret > p["theta"] else "down" if ret < -p["theta"] else "flat"
            brs = {nm: (c.p_up - (oc == "up")) ** 2 + (c.p_down - (oc == "down")) ** 2 + (c.p_flat - (oc == "flat")) ** 2
                   for nm, c in p["fc"].items()}
            for nm in ("ofi", "forced"):
                self.pairs[(p["h"], nm)].append((brs[nm], brs["base"]))
            for name, fc in p["fc"].items():
                br = brs[name]
                self.db.execute("INSERT INTO predictions VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                                (p["ts"], p["sym"], p["h"], name, fc.p_up, fc.p_down, p["theta"], now, ret, oc, br, p["regime"]))
                if name in ("ofi", "forced"):
                    self.cal[(p["h"], name, "up")].add(fc.meta.get("raw_p_up", fc.p_up), float(oc == "up"))
                    self.cal[(p["h"], name, "down")].add(fc.p_down, float(oc == "down"))
                self.models[p["h"]][name].learn(p["x"][name], oc, ret, p["theta"])
            self.n_resolved += 1
        if done:
            self.db.commit()
        return len(done)

    def skill(self, h, name):
        """Brier skill score vs baseline (1 - B_model/B_base) and number of samples."""
        d = self.pairs[(h, name)]
        if len(d) < 30:
            return None, len(d)
        bm, bb = sum(x for x, _ in d) / len(d), sum(y for _, y in d) / len(d)
        return 1 - bm / bb, len(d)

    def significance(self, h, name):
        """t-statistic of the paired Brier improvement. Forecasts are made every `every` s with horizon h, so labels overlap:
        the number of INDEPENDENT samples is n / (h / every). Using raw n would massively overstate evidence."""
        d = self.pairs[(h, name)]
        if len(d) < 30:
            return 0.0, 0.0
        diffs = [b - m for m, b in d]
        n_eff = len(diffs) / max(1.0, h / self.every)
        mu = sum(diffs) / len(diffs)
        sd = math.sqrt(sum((x - mu) ** 2 for x in diffs) / (len(diffs) - 1)) or 1e-12
        return mu / (sd / math.sqrt(max(n_eff, 1e-9))), n_eff

    def trusted(self, h, name, min_eff=30, min_t=2.0, min_skill=0.005):
        s, _ = self.skill(h, name)
        t, n_eff = self.significance(h, name)
        return s is not None and n_eff >= min_eff and t >= min_t and s > min_skill
