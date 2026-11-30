"""Original research hypotheses (H1-H5): prototype, baseline comparison, walk-forward out-of-sample test, incremental value.

Every hypothesis is scored the same way: expanding-window walk-forward fits of a regularized logistic model on
 BASELINE features vs BASELINE + HYPOTHESIS features; block-bootstrap CI on the out-of-sample log-loss / AUC improvement.
Verdicts: KEEP (CI excludes 0 and gain is material) / REJECT (CI excludes material gain) / INCONCLUSIVE (not enough evidence).
No novelty is claimed: related published work exists for each idea (see docs/RESEARCH.md).
"""
from __future__ import annotations
import math
import numpy as np
from ..research.features import FEATURE_NAMES

IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}
BASE_DIR = ["tf_imb_10", "tf_imb_60", "depth_imb5", "queue_imb", "micro_disp_bps", "spread_bps", "ret_10", "ret_60", "vol_ratio"]
BASE_ACT = ["spread_bps", "vol_ratio", "abs_ret_10", "abs_tf_imb_10", "abs_depth_imb5"]

HYPOTHESES = {
    "H1_ofi_flow_divergence": {"target": "direction", "base": BASE_DIR, "add": ["ofi_z10", "ofi_tf_div"],
        "idea": "Event-level order-flow imbalance of the book (not static depth) diverging from executed-trade flow carries information beyond static imbalance.",
        "math": "OFI_t = sum_n [1{Pb_n>=Pb_{n-1}} qb_n - 1{Pb_n<=Pb_{n-1}} qb_{n-1} - 1{Pa_n<=Pa_{n-1}} qa_n + 1{Pa_n>=Pa_{n-1}} qa_{n-1}]; D = z(OFI_10s) - z(TF_10s)"},
    "H2_hawkes_criticality": {"target": "activity", "base": BASE_ACT, "add": ["hawkes_n", "hawkes_load"],
        "idea": "Near-critical self-excitation of aggressive trades (fitted Hawkes branching ratio n=alpha/beta and load lambda(t)/mu) precedes fast, large moves earlier than realized volatility.",
        "math": "lambda(t)=mu+alpha*sum exp(-beta(t-ti)); n=alpha/beta (EM fit); load=log(lambda(t)/mu)"},
    "H3_crossvenue_leadlag": {"target": "direction", "base": BASE_DIR, "add": ["xv_lead", "xv_basis_bps"],
        "idea": "A move on another venue that the primary venue has not yet reflected predicts primary-venue direction (information asymmetry / price discovery).",
        "math": "lead = r_other(3s) - r_primary(3s); basis = (mid_other/mid_primary - 1) in bps"},
    "H4_liquidity_vol_decoupling": {"target": "activity", "base": BASE_ACT, "add": ["liq_vol_decouple", "liq_change"],
        "idea": "Near-touch depth thinning that is NOT explained by volatility (liquidity vacuum) precedes jumps.",
        "math": "D = -log(depth_now/mean(depth_30s)) - clip(log(sigma_10s/sigma_300s), -1, 1)"},
    "H5_reliability_monitor": {"target": "meta", "base": ["confidence"], "add": ["rolling_skill", "hawkes_load", "vol_ratio"],
        "idea": "Predict WHEN the primary forecaster is unreliable (its own rolling skill / drift / regime stress) and abstain; evaluated as AUC for 'primary call is correct'.",
        "math": "meta-label m=1{primary direction correct}; features = |p_up-p_down|, EW rolling skill, regime-stress proxies (López de Prado meta-labeling)"},
}


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return 0.5
    r = np.argsort(np.argsort(s)) + 1.0; return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def build_matrix(X, names):
    cols = []
    for n in names:
        if n.startswith("abs_"): cols.append(np.abs(X[:, IDX[n[4:]]]))
        elif n in IDX: cols.append(X[:, IDX[n]])
        else: raise KeyError(n)
    return np.column_stack(cols)


def walk_forward_pred(Xb, y, start=1500, step=500, C=0.5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    n = len(y); preds = np.full(n, np.nan)
    for a in range(start, n, step):
        tr = slice(0, a - 120)   # embargo of one horizon of rows: overlapping labels never straddle the train/test boundary
        if len(set(y[tr])) < 2: continue
        sc = StandardScaler().fit(Xb[tr]); clf = LogisticRegression(C=C, max_iter=400).fit(np.clip(sc.transform(Xb[tr]), -5, 5), y[tr])
        te = slice(a, min(n, a + step)); preds[te] = clf.predict_proba(np.clip(sc.transform(Xb[te]), -5, 5))[:, 1]
    return preds


def ll(y, p): p = np.clip(p, 1e-6, 1 - 1e-6); return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def block_bootstrap(d, block=120, n=1000, seed=0):
    rng = np.random.default_rng(seed); m = len(d); nb = max(1, m // block); blocks = [d[i * block:(i + 1) * block] for i in range(nb)]; means = []
    for _ in range(n): means.append(np.mean(np.concatenate([blocks[j] for j in rng.integers(0, nb, nb)])))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def verdict(lo, hi, gain, min_gain):
    if lo > 0 and gain >= min_gain: return "KEEP"
    if hi < min_gain: return "REJECT"
    return "INCONCLUSIVE"


def evaluate(ds, name, spec, seed=0, min_gain=0.002):
    """ds: dict(X [n,d], y [n], age [n], ts [n], conf/skill arrays for H5)."""
    X, y, age, H = ds["X"], ds["y"], ds["age"], ds["H"]
    if spec["target"] == "direction": m = y < 2; Xs = X[m]; t = (y[m] == 0).astype(int)
    elif spec["target"] == "activity": Xs = X; t = ((y < 2) & (age < 0.5 * H)).astype(int)
    else:
        return evaluate_meta(ds, name, spec, seed, min_gain)
    if len(t) < 3000 or t.sum() < 100 or t.sum() > len(t) - 100: return {"hypothesis": name, "verdict": "INCONCLUSIVE", "reason": f"insufficient data ({len(t)} rows)"}
    pb = walk_forward_pred(build_matrix(Xs, spec["base"]), t); pe = walk_forward_pred(build_matrix(Xs, spec["base"] + spec["add"]), t)
    ok = ~np.isnan(pb) & ~np.isnan(pe); tt, pb, pe = t[ok], pb[ok], pe[ok]
    d = ll(tt, pb) - ll(tt, pe); lo, hi = block_bootstrap(d, seed=seed)
    ab, ae = auc(tt, pb), auc(tt, pe)
    return {"hypothesis": name, "idea": spec["idea"], "math": spec["math"], "target": spec["target"], "n_oos": int(ok.sum()), "base_rate": float(tt.mean()),
            "baseline_logloss": float(ll(tt, pb).mean()), "extended_logloss": float(ll(tt, pe).mean()), "logloss_gain": float(d.mean()), "gain_ci95": [lo, hi],
            "baseline_auc": ab, "extended_auc": ae, "auc_gain": ae - ab, "verdict": verdict(lo, hi, float(d.mean()), min_gain)}


def evaluate_meta(ds, name, spec, seed=0, min_gain=0.002):
    X, y, P, ts = ds["X"], ds["y"], ds["pred_probs"], ds["ts"]
    m = (y < 2) & ~np.isnan(P[:, 0])
    if m.sum() < 1500: return {"hypothesis": name, "verdict": "INCONCLUSIVE", "reason": f"insufficient champion-era predictions ({int(m.sum())})"}
    pup = P[m, 0] / (P[m, 0] + P[m, 1] + 1e-9); correct = ((pup > 0.5) == (y[m] == 0)).astype(int); conf = np.abs(pup - 0.5)
    skill = ds["rolling_skill"][m]; Xm = X[m]
    F = {"confidence": conf, "rolling_skill": skill, "hawkes_load": Xm[:, IDX["hawkes_load"]], "vol_ratio": Xm[:, IDX["vol_ratio"]]}
    mb = np.column_stack([F[n] for n in spec["base"]]); me = np.column_stack([F[n] for n in spec["base"] + spec["add"]])
    pb = walk_forward_pred(mb, correct, start=800, step=300); pe = walk_forward_pred(me, correct, start=800, step=300); ok = ~np.isnan(pb) & ~np.isnan(pe)
    if ok.sum() < 500: return {"hypothesis": name, "verdict": "INCONCLUSIVE", "reason": "insufficient OOS rows"}
    tt = correct[ok]; d = ll(tt, pb[ok]) - ll(tt, pe[ok]); lo, hi = block_bootstrap(d, seed=seed)
    return {"hypothesis": name, "idea": spec["idea"], "math": spec["math"], "target": "meta-label (primary call correct)", "n_oos": int(ok.sum()), "base_rate": float(tt.mean()),
            "baseline_logloss": float(ll(tt, pb[ok]).mean()), "extended_logloss": float(ll(tt, pe[ok]).mean()), "logloss_gain": float(d.mean()), "gain_ci95": [lo, hi],
            "baseline_auc": auc(tt, pb[ok]), "extended_auc": auc(tt, pe[ok]), "auc_gain": auc(tt, pe[ok]) - auc(tt, pb[ok]), "verdict": verdict(lo, hi, float(d.mean()), min_gain)}


def build_dataset(cfg, events, symbol=None):
    """Run the engine (trading disabled, learning on) and collect resolved labels + the champion's predictions."""
    from ..backtest.runner import run_events
    X = []; y = []; age = []; ts = []; P = []; skill = []; sk = {"v": 0.0, "n": 0}
    sym = symbol or cfg.symbols[0]
    def collect(eng):
        def hook(s, pd, yy, a):
            if s != sym: return
            X.append(pd["x"]); y.append(yy); age.append(a); ts.append(pd["ts"]); pr = pd["pred"]
            if pr is not None and pr.version > 0:
                P.append(pr.probs.copy()); 
                if yy < 2: sk["n"] += 1; hit = float((pr.probs[0] > pr.probs[1]) == (yy == 0)); sk["v"] += 0.02 * (hit - sk["v"]) if sk["n"] > 1 else (hit - sk["v"]); 
            else: P.append(np.array([np.nan] * 3))
            skill.append(sk["v"])
        eng.label_hooks.append(hook)
    from ..engine import PredatorEngine
    from ..memory.store import Store
    eng = PredatorEngine(cfg, Store(":memory:"), segments=[(0, 1e18, "train")], survivor_audit_path=""); collect(eng)
    for ev in events: eng.on_event(ev)
    return {"X": np.array(X), "y": np.array(y), "age": np.array(age), "ts": np.array(ts), "pred_probs": np.array(P), "rolling_skill": np.array(skill), "H": cfg.horizon_s}


def run_all(ds, seed=0): return {k: evaluate(ds, k, v, seed) for k, v in HYPOTHESES.items()}
