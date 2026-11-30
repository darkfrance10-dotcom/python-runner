"""Deterministic, structured agents. No LLM calls anywhere in the latency path.

Every agent: explicit inputs (ctx dict), structured numeric/dict output, defined failure handling (AgentRunner),
measured performance (calls/failures/latency + agent-specific skill) and independent unit tests.
"""
from __future__ import annotations
import csv, math, os, re, time
from collections import deque
import numpy as np
from ..research.features import FEATURE_NAMES, Ewm
from ..research.hmm import GaussianHMM
from ..research.changepoint import CUSUM
from ..memory.store import SimilarityIndex

ADVERSE_BPS = 0.5      # haircut for adverse selection on passive fills (calibrated later from simulated fills)
TIERS = ("OBSERVED", "POTENTIAL", "HIGH_QUALITY", "EXECUTABLE", "REJECTED")


class AgentRunner:
    """Wraps an agent: catches failures (returns None + failed flag), counts latency, tracks health."""
    def __init__(self, agent): self.agent = agent; self.name = agent.name; self.calls = 0; self.failures = 0; self.lat = deque(maxlen=500); self.last_error = None; self.last = None

    def __call__(self, ctx):
        t0 = time.perf_counter(); self.calls += 1
        try:
            out = self.agent.step(ctx); self.last = out; return out
        except Exception as ex:   # failure handling: neutral output upstream decides (ARBITER treats critical failures as WAIT)
            self.failures += 1; self.last_error = repr(ex); self.last = None; return None
        finally: self.lat.append((time.perf_counter() - t0) * 1e6)

    def stats(self):
        s = {"agent": self.name, "calls": self.calls, "failures": self.failures, "avg_latency_us": float(np.mean(self.lat)) if self.lat else 0.0,
             "p99_latency_us": float(np.percentile(self.lat, 99)) if self.lat else 0.0, "last_error": self.last_error}
        if hasattr(self.agent, "skill"): s["skill"] = self.agent.skill()
        return s


# ----------------------------------------------------------------------------------------------- RADAR
class Radar:
    name = "RADAR"
    def __init__(self): self.sp = {}; self.hits = {}
    def step(self, ctx):
        s, f = ctx["symbol"], ctx["f"]; e = self.sp.setdefault(s, Ewm(0.01)); e.update(f["spread_bps"]); an = []
        if f["hawkes_load"] > 1.0: an.append("trade_burst")
        if e.m and f["spread_bps"] > 2.5 * e.m + 0.2: an.append("spread_blowout")
        if f["liq_change"] < -0.7: an.append("liquidity_vacuum")
        if abs(f["liq_pressure"]) > 5: an.append("liquidation_cascade")
        if f["vpin"] > 0.6: an.append("toxic_flow")
        if f["vol_ratio"] > 0.8: an.append("vol_expansion")
        act = min(1.0, 0.25 * len(an) + 0.15 * max(0.0, f["hawkes_load"]))
        for a in an: self.hits[a] = self.hits.get(a, 0) + 1
        return {"activity": act, "anomalies": an, "observed": bool(an)}
    def skill(self): return {"anomaly_counts": dict(self.hits)}


# ----------------------------------------------------------------------------------------------- FLOW
class Flow:
    name = "FLOW"
    def __init__(self): self.pending = {}; self.hit = deque(maxlen=500)
    def step(self, ctx):
        f = ctx["f"]
        score = math.tanh(0.9 * f["tf_imb_10"] + 0.35 * f["ofi_z10"] / 2 + 0.25 * f["hawkes_dir"] / 2 + 0.2 * f["tf_imb_60"])
        conf = min(1.0, abs(score))
        self.pending[ctx["ts"]] = (score, ctx["meta"]["mid"])
        for t in [t for t in self.pending if ctx["ts"] - t >= 30]:       # self-measured directional hit rate at 30s
            sc, m0 = self.pending.pop(t)
            if abs(sc) > 0.3: self.hit.append(1.0 if (ctx["meta"]["mid"] - m0) * sc > 0 else 0.0)
        return {"direction": score, "confidence": conf, "vpin": f["vpin"], "ofi_z": f["ofi_z10"], "hawkes_n": f["hawkes_n"], "toxic": f["vpin"] > 0.6}
    def skill(self): return {"hit_rate_30s": float(np.mean(self.hit)) if self.hit else None, "n": len(self.hit)}


# ----------------------------------------------------------------------------------------------- LIQUIDITY
class Liquidity:
    name = "LIQUIDITY"
    def __init__(self): self.depth = {}
    def impact_bps(self, side, notional, meta):
        book = meta["asks"] if side == "BUY" else meta["bids"]; mid = meta["mid"]; rem = notional; cost = 0.0; got = 0.0
        for p, q in book:
            take = min(q * p, rem); cost += take / p * p; got += take / p; rem -= take
            if rem <= 1e-9: break
        if rem > 1e-6 or got <= 0: return None
        vwap = notional / got
        return abs(vwap / mid - 1) * 1e4
    def step(self, ctx):
        s, f, meta = ctx["symbol"], ctx["f"], ctx["meta"]; d = self.depth.setdefault(s, deque(maxlen=600)); d.append(meta["depth_usd"])
        med = float(np.median(d)); ratio = meta["depth_usd"] / med if med > 0 else 1.0
        imp = self.impact_bps("BUY", ctx.get("notional", 1000.0), meta)
        return {"spread_bps": f["spread_bps"], "depth_usd": meta["depth_usd"], "depth_ratio": ratio, "queue_imb": f["queue_imb"], "depth_imb": f["depth_imb5"],
                "micro_disp_bps": f["micro_disp_bps"], "impact_bps": imp, "vacuum": f["liq_change"] < -0.7,
                "ok": (imp is not None and imp < 3.0 and f["spread_bps"] < 3.0 and ratio > 0.4), "direction": math.tanh(0.6 * f["depth_imb_w"] + 0.4 * f["micro_disp_bps"] / 0.5)}


# ----------------------------------------------------------------------------------------------- QUANT
class Quant:
    name = "QUANT"
    REGIMES = ("CALM", "NORMAL", "ACTIVE")
    def __init__(self): self.buf = {}; self.hmm = {}; self.cp = {}; self.n = {}
    def step(self, ctx):
        s, f, meta = ctx["symbol"], ctx["f"], ctx["meta"]
        x = [math.log(meta["sigma_1s_bps"] + 1e-3), abs(f["tf_imb_10"]), f["hawkes_load"]]
        b = self.buf.setdefault(s, deque(maxlen=3000)); b.append(x); self.n[s] = self.n.get(s, 0) + 1
        if self.n[s] in (400, 1500) or (self.n[s] % 3600 == 0):
            h = GaussianHMM(3); 
            if h.fit(np.array(b)): self.hmm[s] = h
        regime, probs = "UNKNOWN", None
        if s in self.hmm:
            pr = self.hmm[s].filter_step(x); probs = pr.tolist(); regime = self.REGIMES[int(np.argmax(pr))]
        cp = self.cp.setdefault(s, CUSUM(k=0.5, h=8.0)); fired = cp.update(f["ret_10"] / (meta["sigma_1s_bps"] * math.sqrt(10) + 1e-6))
        score = math.tanh(0.5 * f["tf_imb_10"] + 0.3 * f["depth_imb5"] + 0.2 * f["xv_lead"])
        return {"regime": regime, "regime_probs": probs, "changepoint": int(fired), "sigma_h_bps": meta["sigma_h_bps"], "kyle_lambda": f["kyle_lambda"],
                "entropy": f["entropy"], "xv_lead": f["xv_lead"], "direction": score}


# ----------------------------------------------------------------------------------------------- MACRO (limited, honest)
class Macro:
    name = "MACRO"
    def __init__(self, calendar_path=None):
        self.events = []
        if calendar_path and os.path.exists(calendar_path):
            with open(calendar_path, newline="") as fh:
                for r in csv.DictReader(fh):
                    try: self.events.append((float(r["start_ts"]), float(r["end_ts"]), r.get("label", "")))
                    except Exception: pass
    def step(self, ctx):
        ts, f = ctx["ts"], ctx["f"]; mins = (ts % 28800)
        near_funding = mins < 120 or mins > 28800 - 120
        black = [l for a, b, l in self.events if a <= ts <= b]
        mult = 1.0 * (0.5 if near_funding else 1.0)
        return {"status": "LIMITED: derivatives context + user event calendar only; no external macro/news feed connected",
                "funding_bps": f["funding_bps"], "premium_bps": f["premium_bps"], "near_funding_settlement": near_funding,
                "blackout": bool(black), "blackout_labels": black, "risk_multiplier": 0.0 if black else mult}


# ----------------------------------------------------------------------------------------------- MEMORY
class Memory:
    name = "MEMORY"
    def __init__(self): self.idx = SimilarityIndex(len(FEATURE_NAMES)); self.agent_perf = {}; self.n_obs = 0
    def step(self, ctx):
        x = ctx["x"]; r = self.idx.query(x, k=60, regime=ctx.get("regime")); return {"similar": r, "n_stored": min(self.idx.n, self.idx.cap)}
    def learn(self, x, y, regime): self.idx.add(x, {"y": y, "regime": regime}); self.n_obs += 1
    def skill(self): return {"stored": self.idx.n}


# ----------------------------------------------------------------------------------------------- PREDICTOR
class Predictor:
    name = "PREDICTOR"
    def __init__(self, forecasters): self.fc = forecasters; self.last = {}
    def step(self, ctx):
        s = ctx["symbol"]; x = ctx["x"]; fe = self.fc[s]
        pred = fe.predict(x, ctx["meta"], ctx["ts"]); live = fe.live_predict(x)
        self.last[s] = pred; ctx["live_p"] = live
        return pred
    def skill(self): return {s: fe.diagnostics() for s, fe in self.fc.items()}


# ----------------------------------------------------------------------------------------------- HUNTER (opportunity discovery + scoring)
class Hunter:
    name = "HUNTER"
    def __init__(self, cfg): self.cfg = cfg; self.counts = {t: 0 for t in TIERS}; self.rejects = {}

    def costs_bps(self, spread_bps, impact_bps):
        c = self.cfg; fm = c.maker_fee * 1e4; ft = c.taker_fee * 1e4; slip = (impact_bps or 0.0) + spread_bps / 2.0
        return fm, ft, slip

    def evaluate_side(self, side, pred, liq, spread_bps, n_eff):
        w = pred.w_bps; pt, ps, po = (pred.probs[0], pred.probs[1], pred.probs[2]) if side == "BUY" else (pred.probs[1], pred.probs[0], pred.probs[2])
        fm, ft, slip = self.costs_bps(spread_bps, liq["impact_bps"])
        ev = (pt * (w - 2 * fm) + ps * (-w - fm - ft - slip) + po * (-(fm + ft) - spread_bps / 2.0)) - ADVERSE_BPS
        n = max(n_eff, 1.0); se = w * 2.0 * math.sqrt(max(pt * (1 - pt) + ps * (1 - ps), 1e-4) / n)
        lcb = ev - 1.0 * se
        return {"side": side, "p_target": float(pt), "p_stop": float(ps), "p_timeout": float(po), "ev_bps": float(ev), "ev_lcb_bps": float(lcb),
                "w_bps": float(w), "cost_floor_bps": 2 * fm + ft + slip, "prob_edge": float(pt - ps)}

    def step(self, ctx):
        pred, liq, flow, quant, macro, mem, radar = (ctx[k] for k in ("pred", "liq", "flow", "quant", "macro", "mem", "radar"))
        cfg = self.cfg; f = ctx["f"]; out = {"tier": "OBSERVED", "reasons": [], "candidate": None, "oqi": 0.0}
        cands = [self.evaluate_side(s, pred, liq, f["spread_bps"], pred.n_eff) for s in ("BUY", "SELL")]
        best = max(cands, key=lambda c: c["ev_lcb_bps"]); out["candidate"] = best; out["both"] = cands
        r = out["reasons"]
        if not pred.tradable: r.append(pred.reason or "predictor not tradable")
        if pred.reliability < 0.3: r.append(f"low reliability {pred.reliability:.2f}")
        if pred.uncertainty > cfg.max_uncertainty: r.append(f"uncertainty {pred.uncertainty:.2f} > {cfg.max_uncertainty}")
        if best["prob_edge"] < cfg.min_prob_edge: r.append(f"prob edge {best['prob_edge']:.3f} < {cfg.min_prob_edge}")
        if best["ev_lcb_bps"] < cfg.min_ev_bps: r.append(f"EV_lcb {best['ev_lcb_bps']:.2f}bps < {cfg.min_ev_bps}")
        if best["w_bps"] < 1.5 * best["cost_floor_bps"] * 0.5: r.append("barrier below cost floor")
        if not liq["ok"]: r.append("liquidity not ok")
        if macro["blackout"]: r.append("event blackout")
        if radar["anomalies"] and any(a in radar["anomalies"] for a in ("spread_blowout", "liquidation_cascade")): r.append("market anomaly: " + ",".join(radar["anomalies"]))
        if ctx.get("data_quality", 1.0) < cfg.min_data_quality: r.append("data quality")
        sim = mem.get("similar") if mem else None
        if sim and sim["n"] >= 20:
            memp = sim["p_up"] - sim["p_down"]
            if (best["side"] == "BUY" and memp < -0.15) or (best["side"] == "SELL" and memp > 0.15): r.append("similar historical conditions disagree")
        agree = 1.0 + 0.25 * (np.sign(flow["direction"]) == (1 if best["side"] == "BUY" else -1)) + 0.25 * (np.sign(quant["xv_lead"]) == (1 if best["side"] == "BUY" else -1) and abs(quant["xv_lead"]) > 0.3)
        out["oqi"] = float(max(0.0, best["ev_lcb_bps"]) / max(best["cost_floor_bps"], 1e-6) * pred.reliability * (1 - pred.uncertainty) * agree)
        if not r: tier = "EXECUTABLE"
        elif best["ev_bps"] <= 0 or not pred.tradable: tier = "OBSERVED" if (radar["observed"] or best["ev_bps"] <= 0) else "POTENTIAL"
        elif len(r) == 1 and "EV_lcb" in r[0]: tier = "HIGH_QUALITY" if best["prob_edge"] >= cfg.min_prob_edge and best["ev_bps"] > 0 else "POTENTIAL"
        else: tier = "POTENTIAL" if best["ev_bps"] > 0 else "OBSERVED"
        hard = [x for x in r if x.startswith(("liquidity", "event", "market anomaly", "data quality", "similar", "uncertainty", "low reliability"))]
        out["tier"] = "REJECTED" if (hard and best["ev_bps"] > 0 and best["prob_edge"] > 0) else tier
        self.counts[out["tier"]] += 1
        for x in r:
            k = re.sub(r"[-+]?\d+(\.\d+)?", "#", x)[:40]; self.rejects[k] = self.rejects.get(k, 0) + 1
        return out


# ----------------------------------------------------------------------------------------------- EXECUTION PLANNER
class ExecutionPlanner:
    name = "EXECUTION"
    LOT = {"BTCUSDT": 0.001, "ETHUSDT": 0.001, "SOLUSDT": 0.01}
    def __init__(self, cfg): self.cfg = cfg
    def plan(self, cand, meta, symbol):
        side = cand["side"]; w = cand["w_bps"] / 1e4
        entry = meta["bid"] if side == "BUY" else meta["ask"]         # passive post-only at the touch (maker)
        stop = entry * (1 - w) if side == "BUY" else entry * (1 + w); target = entry * (1 + w) if side == "BUY" else entry * (1 - w)
        return {"side": side, "entry": entry, "stop": stop, "target": target, "entry_type": "LIMIT_POST_ONLY", "entry_timeout_s": self.cfg.entry_timeout_s,
                "max_hold_s": self.cfg.max_hold_s, "w_bps": cand["w_bps"]}
    def lot(self, symbol, qty):
        l = self.LOT.get(symbol, 0.001); return math.floor(qty / l + 1e-9) * l


# ----------------------------------------------------------------------------------------------- ARBITER
class Arbiter:
    name = "ARBITER"
    CRITICAL = ("PREDICTOR", "LIQUIDITY", "QUANT", "FLOW", "RADAR")
    def __init__(self, cfg): self.cfg = cfg; self.last_trade = {}; self.decisions = {"TRADE": 0, "WAIT": 0}
    def decide(self, ctx, hunt, outputs):
        reasons = []
        for n in self.CRITICAL:
            if outputs.get(n) is None: reasons.append(f"critical agent {n} failed")
        if hunt is None: reasons.append("HUNTER failed")
        else:
            if hunt["tier"] != "EXECUTABLE": reasons += hunt["reasons"] or [f"tier={hunt['tier']}"]
        if ctx["ts"] - self.last_trade.get(ctx["symbol"], -1e18) < self.cfg.cooldown_s: reasons.append("cooldown")
        if not ctx.get("trading_enabled", True): reasons.append("trading disabled (segment/manual pause)")
        ok = not reasons
        self.decisions["TRADE" if ok else "WAIT"] += 1
        return {"action": "TRADE" if ok else "WAIT", "reasons": reasons}
