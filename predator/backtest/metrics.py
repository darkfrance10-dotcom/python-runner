"""Performance metrics. Every report is labelled with its data segment (train / validation / oos)."""
from __future__ import annotations
import math
import numpy as np


def max_drawdown(equity):
    e = np.asarray(equity, float)
    if len(e) < 2: return 0.0, 0.0
    peak = np.maximum.accumulate(e); dd = (peak - e) / np.where(peak > 0, peak, 1)
    return float(dd.max()), float((peak - e).max())


def sharpe_sortino(equity_curve, periods_per_year=365 * 24 * 12):
    """Computed on 5-second-sampled equity series resampled to 5-minute returns."""
    if len(equity_curve) < 10: return None, None
    ts = np.array([t for t, _ in equity_curve]); eq = np.array([e for _, e in equity_curve])
    bins = np.floor((ts - ts[0]) / 300.0).astype(int); last = {}
    for b, e in zip(bins, eq): last[b] = e
    v = np.array([last[k] for k in sorted(last)])
    if len(v) < 5: return None, None
    r = np.diff(v) / v[:-1]; sd = r.std(ddof=1)
    sh = float(r.mean() / sd * math.sqrt(periods_per_year)) if sd > 0 else None
    dn = r[r < 0]; dsd = math.sqrt(np.mean(dn ** 2)) if len(dn) else 0.0
    so = float(r.mean() / dsd * math.sqrt(periods_per_year)) if dsd > 0 else None
    return sh, so


def trade_metrics(trades, equity_curve=None, initial=1000.0, duration_s=None):
    n = len(trades)
    out = {"trades": n}
    if n == 0:
        out.update({"win_rate": None, "net_pnl": 0.0, "profit_factor": None, "expectancy": None, "avg_win": None, "avg_loss": None}); return out
    net = np.array([t["net"] for t in trades]); wins = net[net > 0]; losses = net[net <= 0]
    out.update({"win_rate": float(len(wins) / n), "net_pnl": float(net.sum()), "gross_pnl": float(sum(t["gross"] for t in trades)),
                "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else None,
                "expectancy": float(net.mean()), "avg_win": float(wins.mean()) if len(wins) else None, "avg_loss": float(losses.mean()) if len(losses) else None,
                "fees": float(sum(t["fees"] for t in trades)), "slippage": float(sum(t["slippage"] for t in trades)), "funding": float(sum(t["funding"] for t in trades)),
                "avg_hold_s": float(np.mean([t["closed_ts"] - t["opened_ts"] for t in trades])),
                "exit_reasons": {r: sum(1 for t in trades if t["reason"] == r) for r in {t["reason"] for t in trades}}})
    ec = [e for _, e in equity_curve] if equity_curve else list(initial + np.cumsum(net))
    mdd_pct, mdd_abs = max_drawdown(ec); out["max_drawdown_pct"] = mdd_pct; out["max_drawdown_abs"] = mdd_abs
    out["recovery_factor"] = float(net.sum() / mdd_abs) if mdd_abs > 0 else None
    if equity_curve:
        sh, so = sharpe_sortino(equity_curve); out["sharpe"] = sh; out["sortino"] = so
        out["exposure"] = float(sum(t["closed_ts"] - t["opened_ts"] for t in trades) / max(1.0, equity_curve[-1][0] - equity_curve[0][0]))
    if duration_s: out["trades_per_day"] = n / (duration_s / 86400.0)
    out["per_symbol"] = {s: {"n": sum(1 for t in trades if t["symbol"] == s), "net": float(sum(t["net"] for t in trades if t["symbol"] == s))} for s in {t["symbol"] for t in trades}}
    out["per_regime"] = {r: {"n": sum(1 for t in trades if t["regime"] == r), "net": float(sum(t["net"] for t in trades if t["regime"] == r)),
                              "win_rate": float(np.mean([t["net"] > 0 for t in trades if t["regime"] == r]))} for r in {t["regime"] for t in trades}}
    return out


def calibration_report(samples, bins=10):
    """samples: list of (probs(3), y). Reports Brier, log-loss, ECE, and false-positive rate of 'directional call' (p_dir>0.5 but wrong)."""
    if not samples: return {"n": 0}
    P = np.array([s[0] for s in samples]); Y = np.array([s[1] for s in samples]); n = len(Y)
    brier = float(np.mean(np.sum((P - np.eye(3)[Y]) ** 2, axis=1))); ll = float(-np.mean(np.log(np.clip(P[np.arange(n), Y], 1e-9, 1))))
    conf = P.max(1); hit = (P.argmax(1) == Y).astype(float); e = 0.0; rel = []
    for b in range(bins):
        m = (conf >= b / bins) & (conf < (b + 1) / bins + (1e-9 if b == bins - 1 else 0))
        if m.any(): e += m.sum() / n * abs(hit[m].mean() - conf[m].mean()); rel.append((b / bins, int(m.sum()), float(conf[m].mean()), float(hit[m].mean())))
    call = np.maximum(P[:, 0], P[:, 1]) > 0.5; wrong = call & (Y != P[:, :2].argmax(1))
    return {"n": n, "brier": brier, "log_loss": ll, "ece": float(e), "reliability_bins": rel, "directional_calls": int(call.sum()),
            "false_positive_rate": float(wrong.sum() / call.sum()) if call.sum() else None}
