"""Decision intelligence: combine independent forecasters, apply regime/liquidity/cost gates, size, explain.
Every rejected trade carries the failed gate, so Telegram can say WHY."""
import math
from dataclasses import dataclass, field
from risk.position_sizing import size_notional


@dataclass
class DecisionParams:
    horizon: int = 300
    taker_fee_bps: float = 10.0
    slip_bps: float = 1.0
    margin_bps: float = 5.0
    p_min: float = 0.30
    edge_min: float = 0.12
    conf_min: float = 0.40
    max_disagreement: float = 0.30
    max_spread_bps: float = 8.0
    depth_mult: float = 20.0
    cascade_max: float = 0.50
    stop_k: float = 1.5
    tp_k: float = 2.0
    time_stop_mult: float = 2.0
    kelly_mult: float = 0.25
    risk_pct: float = 0.005
    min_notional: float = 10.0
    require_skill: bool = True
    allowed_regimes: tuple = ("QUIET", "ACTIVE")


@dataclass
class Decision:
    sym: str
    ts: float
    action: str = "none"           # enter | none
    reason: str = ""
    gates: list = field(default_factory=list)   # (name, passed, detail)
    ensemble: dict = field(default_factory=dict)
    models: dict = field(default_factory=dict)
    qty: float = 0.0
    limit_px: float = 0.0
    stop_bps: float = 0.0
    tp_bps: float = 0.0
    notional: float = 0.0
    regime: str = "UNKNOWN"


class DecisionEngine:
    def __init__(self, params: DecisionParams = None):
        self.p = params or DecisionParams()

    def ensemble(self, fcs, predictor):
        H, p = self.p.horizon, self.p
        names = [n for n in ("ofi", "forced") if (not p.require_skill) or predictor.trusted(H, n)]
        info = {n: {"p_up": fcs[H][n].p_up, "p_down": fcs[H][n].p_down, "exp_bps": fcs[H][n].exp_ret_bps,
                    "conf": fcs[H][n].confidence, "skill": predictor.skill(H, n)[0], "n": predictor.skill(H, n)[1],
                    "trusted": predictor.trusted(H, n)} for n in ("ofi", "forced")}
        if not names:
            return None, info
        w = {n: max(predictor.skill(H, n)[0] or 0.005, 0.005) for n in names}
        tw = sum(w.values())
        e = {k: sum(w[n] * getattr(fcs[H][n], k) for n in names) / tw for k in ("p_up", "p_down", "exp_ret_bps", "confidence")}
        edges = [fcs[H][n].p_up - fcs[H][n].p_down for n in names]
        e["disagreement"] = (max(edges) - min(edges)) if len(edges) > 1 else 0.0
        e["models"] = names
        e["p_cascade"] = fcs[H]["forced"].meta.get("p_cascade", 0.0)
        return e, info

    def decide_entry(self, f, fcs, predictor, regime, rconf, equity, cash, max_position_pct, taker_fee_bps=None):
        p = self.p
        d = Decision(f["sym"], f["ts"], regime=regime)
        fee = p.taker_fee_bps if taker_fee_bps is None else taker_fee_bps
        e, d.models = self.ensemble(fcs, predictor)
        gates = d.gates
        gates.append(("regime", regime in p.allowed_regimes, f"{regime} ({rconf:.0%})"))
        gates.append(("skill", e is not None, "no model has beaten the baseline yet" if e is None else "ok: " + "+".join(e["models"])))
        if e is None:
            return self._finish(d, gates)
        d.ensemble = e
        cost = 2 * fee + f["spread_bps"] + 2 * p.slip_bps
        net = e["exp_ret_bps"] - cost
        gates += [
            ("probability", e["p_up"] >= p.p_min and e["p_up"] - e["p_down"] >= p.edge_min,
             f"p_up {e['p_up']:.2f}, p_down {e['p_down']:.2f}"),
            ("net_edge", net >= p.margin_bps, f"exp {e['exp_ret_bps']:.1f}bps - costs {cost:.1f}bps = {net:.1f}"),
            ("confidence", e["confidence"] >= p.conf_min, f"{e['confidence']:.2f}"),
            ("agreement", e["disagreement"] <= p.max_disagreement, f"disagreement {e['disagreement']:.2f}"),
            ("cascade", e["p_cascade"] <= p.cascade_max, f"p_cascade {e['p_cascade']:.2f}"),
            ("spread", f["spread_bps"] <= p.max_spread_bps, f"{f['spread_bps']:.1f}bps"),
        ]
        sig_h = f["vol_1s"] * math.sqrt(p.horizon) * 1e4
        stop = max(p.stop_k * sig_h, 15.0)
        tp = max(p.tp_k * sig_h, stop * 1.3)
        p_win = e["p_up"] / max(e["p_up"] + e["p_down"], 1e-9)
        notional, br = size_notional(equity, cash, p_win, tp, stop, max_position_pct, p.kelly_mult, p.risk_pct)
        gates.append(("size", notional >= p.min_notional, f"${notional:.2f} (min ${p.min_notional:.0f})"))
        gates.append(("liquidity", f["depth_top5"] * f["mid"] >= p.depth_mult * max(notional, 1.0),
                      f"depth ${f['depth_top5'] * f['mid']:,.0f} vs {p.depth_mult:.0f}x order"))
        d.stop_bps, d.tp_bps, d.notional = stop, tp, notional
        d.limit_px = f["ask"] * (1 + 2 * p.slip_bps / 1e4)
        d.qty = notional / d.limit_px if d.limit_px else 0.0
        return self._finish(d, gates)

    @staticmethod
    def _finish(d, gates):
        bad = [g for g in gates if not g[1]]
        d.action = "none" if bad else "enter"
        d.reason = "all gates passed" if not bad else f"rejected: {bad[0][0]} ({bad[0][2]})"
        return d

    def exit_reason(self, f, fcs, predictor, meta, now, regime):
        p = self.p
        if f["bid"] <= meta["stop_px"]:
            return "stop-loss"
        if f["bid"] >= meta["tp_px"]:
            return "take-profit"
        if now - meta["entry_ts"] >= p.time_stop_mult * p.horizon:
            return "time stop"
        e, _ = self.ensemble(fcs, predictor)
        if e and e["p_down"] - e["p_up"] > 0.25:
            return "model flip (p_down > p_up)"
        if e and e["p_cascade"] > 0.7 and regime == "STRESSED":
            return "cascade risk in STRESSED regime"
        return None
