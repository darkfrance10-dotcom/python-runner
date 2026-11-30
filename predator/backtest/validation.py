"""Scientific validation tools: Monte Carlo, ablation, sensitivity, walk-forward, and leakage / lookahead controls."""
from __future__ import annotations
import copy
import numpy as np
from ..config import Config
from .metrics import trade_metrics, max_drawdown
from .runner import run_events, report


def monte_carlo(trades, initial=1000.0, n=2000, seed=0, ruin_dd=0.10):
    """Bootstrap resampling of trade net P&L (order shuffled, with replacement). Reports distribution of outcomes."""
    if len(trades) < 10: return {"n_trades": len(trades), "note": "too few trades for Monte Carlo"}
    rng = np.random.default_rng(seed); net = np.array([t["net"] for t in trades]); fin = []; dds = []; ruin = 0
    for _ in range(n):
        s = rng.choice(net, size=len(net), replace=True); eq = initial + np.cumsum(s); dd, _ = max_drawdown(np.r_[initial, eq])
        fin.append(eq[-1]); dds.append(dd); ruin += dd >= ruin_dd
    fin = np.array(fin); dds = np.array(dds)
    return {"n_trades": len(net), "final_equity_p5": float(np.percentile(fin, 5)), "final_equity_p50": float(np.percentile(fin, 50)), "final_equity_p95": float(np.percentile(fin, 95)),
            "prob_loss": float((fin < initial).mean()), "max_dd_p50": float(np.percentile(dds, 50)), "max_dd_p95": float(np.percentile(dds, 95)), f"prob_dd>={ruin_dd:.0%}": ruin / n,
            "expectancy_ci95": [float(np.percentile([np.mean(rng.choice(net, len(net))) for _ in range(1000)], q)) for q in (2.5, 97.5)]}


def sign_flip_test(trades, n=5000, seed=0):
    """Null of zero expectancy: randomly flip trade P&L signs around 0 (cost-agnostic) -> p-value for mean >= observed."""
    if len(trades) < 10: return None
    net = np.array([t["net"] for t in trades]); obs = net.mean(); rng = np.random.default_rng(seed)
    cnt = sum((rng.choice([-1, 1], len(net)) * np.abs(net)).mean() >= obs for _ in range(n)); return {"observed_mean": float(obs), "p_value": (cnt + 1) / (n + 1)}


def ablation(cfg, events_factory, segments, groups, metric_seg="oos"):
    """Re-run the full pipeline with each feature group disabled; report change in net expectancy / PnL on `metric_seg`."""
    res = {}
    base = run_events(cfg, events_factory(), segments); b = report(base, segments)["segments"][metric_seg]; res["baseline"] = {"net": b["net_pnl"], "trades": b["trades"], "expectancy": b["expectancy"]}
    for g in groups:
        e = run_events(cfg, events_factory(), segments, disabled_groups=(g,)); m = report(e, segments)["segments"][metric_seg]
        res[g] = {"net": m["net_pnl"], "trades": m["trades"], "expectancy": m["expectancy"], "delta_net_vs_baseline": m["net_pnl"] - b["net_pnl"]}
    return res


def sensitivity(cfg, events_factory, segments, grid, metric_seg="oos"):
    """grid: {param_name: [values]} over Config fields (e.g. min_ev_bps, latency_ms, taker_fee, barrier_k). One-at-a-time sweep."""
    out = {}
    for k, vals in grid.items():
        out[k] = []
        for v in vals:
            e = run_events(cfg.with_(**{k: v}), events_factory(), segments); m = report(e, segments)["segments"][metric_seg]
            out[k].append({"value": v, "trades": m["trades"], "net": m["net_pnl"], "win_rate": m["win_rate"], "profit_factor": m["profit_factor"]})
    return out


def cost_sensitivity(cfg, events_factory, segments, mults=(0.5, 1.0, 1.5, 2.0), metric_seg="oos"):
    out = []
    for c in mults:
        e = run_events(cfg, events_factory(), segments, cost_mult=c); m = report(e, segments)["segments"][metric_seg]
        out.append({"cost_mult": c, "trades": m["trades"], "net": m["net_pnl"], "win_rate": m["win_rate"], "profit_factor": m["profit_factor"]})
    return out


def walk_forward(cfg, events_factory, t0, t1, n_folds=3, train_frac=0.5, val_frac=0.2, grid_min_ev=(0.5, 1.0, 2.0)):
    """Expanding-window walk-forward. For each fold: models learn on [t0, train_end) (no trading), min_ev_bps is chosen on the
    validation window ONLY, then evaluated once on the following test window. Returns per-fold validation and test results."""
    span = t1 - t0; fold_len = span * (1 - train_frac) / n_folds; folds = []
    for i in range(n_folds):
        te_s = t0 + span * train_frac + i * fold_len; te_e = te_s + fold_len; va_s = te_s - val_frac * span / n_folds * 1.0; tr_e = va_s
        segs = [(t0, tr_e, "train"), (va_s, te_s, "validation"), (te_s, te_e, "oos")]
        best = None; val = {}
        for ev in grid_min_ev:
            e = run_events(cfg.with_(min_ev_bps=ev), (x for x in events_factory() if x["ts"] < te_e), segs); r = report(e, segs)["segments"]
            val[ev] = {"validation_net": r["validation"]["net_pnl"], "validation_trades": r["validation"]["trades"], "test_net": r["oos"]["net_pnl"], "test_trades": r["oos"]["trades"], "test": r["oos"]}
            if best is None or val[ev]["validation_net"] > val[best]["validation_net"]: best = ev
        folds.append({"fold": i, "window": [tr_e, va_s, te_s, te_e], "chosen_min_ev_bps": best, "validation_net_chosen": val[best]["validation_net"],
                      "test_net_chosen": val[best]["test_net"], "test_trades_chosen": val[best]["test_trades"], "all": {k: {kk: vv for kk, vv in v.items() if kk != "test"} for k, v in val.items()}})
    return {"folds": folds, "oos_net_total": float(sum(f["test_net_chosen"] for f in folds)), "oos_trades_total": int(sum(f["test_trades_chosen"] for f in folds))}


def truncation_invariance(cfg, events, probe_every=500, tol=1e-9):
    """Lookahead-bias detector: features computed at time t on the full stream must equal features computed on the
    stream truncated at t (no future information). Returns (ok, n_checked, first_violation)."""
    from ..research.features import FeatureEngine
    evs = list(events); idxs = list(range(2000, len(evs), max(probe_every, len(evs) // 12)))[:10]
    def feed(fe, evlist, p):
        out = None
        for ev in evlist:
            if ev["venue"] != cfg.primary_venue or ev["symbol"] != cfg.symbols[0]: continue
            if ev["kind"] == "trade": fe.on_trade(ev["ts"], ev["price"], ev["qty"], ev["side"])
            elif ev["kind"] == "book": fe.on_book(ev["ts"], ev["bids"], ev["asks"])
        return fe
    checked = 0
    for i in idxs:
        probe_ts = evs[i]["ts"]
        full = feed(FeatureEngine(cfg.horizon_s), [e for e in evs if e["ts"] <= probe_ts], None); trunc = feed(FeatureEngine(cfg.horizon_s), evs[: i + 1], None)
        a = full.compute(probe_ts); b = trunc.compute(probe_ts)
        if (a is None) != (b is None): return False, checked, {"index": i, "why": "readiness differs"}
        if a is None: continue
        for k in a[0]:
            if abs(a[0][k] - b[0][k]) > tol: return False, checked, {"index": i, "feature": k, "full": a[0][k], "trunc": b[0][k]}
        checked += 1
    return True, checked, None


def permutation_control(cfg, events_factory, segments, seed=0):
    """Negative control: shuffle trade-side labels (destroy order-flow information, keep everything else). The system must NOT
    produce positive net P&L beyond costs on average; a profitable permuted run indicates leakage or a simulator exploit."""
    rng = np.random.default_rng(seed)
    def shuffled():
        for ev in events_factory():
            if ev["kind"] == "trade" and rng.random() < 0.5: ev = dict(ev); ev["side"] = "BUY" if ev["side"] == "SELL" else "SELL"
            yield ev
    e = run_events(cfg, shuffled(), segments); return report(e, segments)
