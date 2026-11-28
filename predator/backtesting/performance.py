import math
from collections import defaultdict


def _mean(x): return sum(x) / len(x) if x else 0.0
def _std(x):
    if len(x) < 2: return 0.0
    m = _mean(x); return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def max_drawdown(eqs):
    peak, mdd = -1e18, 0.0
    for e in eqs:
        peak = max(peak, e); mdd = max(mdd, (peak - e) / peak if peak > 0 else 0)
    return mdd


def sharpe_sortino(curve, periods_per_year=None):
    """curve: [(ts, equity)] sampled at ~regular intervals. Returns (sharpe, sortino) annualized, or None if too short."""
    if len(curve) < 10:
        return None, None
    eq = [e for _, e in curve]
    r = [eq[i] / eq[i - 1] - 1 for i in range(1, len(eq))]
    dt = (curve[-1][0] - curve[0][0]) / (len(curve) - 1)
    ppy = periods_per_year or (365 * 86400 / dt)
    sd = _std(r)
    dn = math.sqrt(_mean([min(x, 0) ** 2 for x in r]))
    return (_mean(r) / sd * math.sqrt(ppy) if sd else None), (_mean(r) / dn * math.sqrt(ppy) if dn else None)


def trade_metrics(trades):
    """trades: list of dicts with net_pnl, fees, slip, regime, entry_ts, exit_ts."""
    n = len(trades)
    pn = [t["net_pnl"] for t in trades]
    w, l = [p for p in pn if p > 0], [p for p in pn if p <= 0]
    byreg = defaultdict(list)
    for t in trades:
        byreg[t.get("regime", "?")].append(t["net_pnl"])
    return {"trades": n, "net_pnl": sum(pn), "win_rate": len(w) / n if n else None,
            "profit_factor": sum(w) / abs(sum(l)) if l and sum(l) else None,
            "avg_win": _mean(w) if w else None, "avg_loss": _mean(l) if l else None,
            "expectancy": _mean(pn) if n else None, "fees": sum(t["fees"] for t in trades),
            "slippage": sum(t["slip"] for t in trades),
            "by_regime": {k: {"n": len(v), "pnl": sum(v)} for k, v in byreg.items()}}


def full_report(curve, trades, initial):
    sh, so = sharpe_sortino(curve)
    m = trade_metrics(trades)
    m.update({"sharpe": sh, "sortino": so, "max_drawdown": max_drawdown([e for _, e in curve]) if curve else 0.0,
              "return_pct": (curve[-1][1] / initial - 1) if curve else 0.0})
    if curve:
        days = max((curve[-1][0] - curve[0][0]) / 86400, 1e-9)
        m["trades_per_day"] = m["trades"] / days
    return m


def format_report(m, title):
    f = lambda v, p=2: "n/a" if v is None else f"{v:.{p}f}"
    reg = "\n".join(f"  {k}: {v['n']} trades, ${v['pnl']:.2f}" for k, v in m["by_regime"].items()) or "  none"
    return (f"{title} (SIMULATED)\nTrades: {m['trades']} | Net P&L: ${m['net_pnl']:.2f}\nWin rate: {f(m['win_rate'] and m['win_rate'] * 100, 0)}% "
            f"| PF: {f(m['profit_factor'])} | Expectancy: ${f(m['expectancy'], 3)}\nAvg win/loss: ${f(m['avg_win'])} / ${f(m['avg_loss'])}\n"
            f"Sharpe: {f(m.get('sharpe'))} | Sortino: {f(m.get('sortino'))} | MaxDD: {m.get('max_drawdown', 0):.2%}\n"
            f"Fees: ${m['fees']:.2f} | Slippage: ${m['slippage']:.2f}\nBy regime:\n{reg}")
