"""PredatorEngine: deterministic event-driven core. All time comes from event timestamps (plus an optional
`advance(now)` clock for live stale-data monitoring), so replays/backtests are exactly reproducible.

Pipeline per decision tick (primary venue, per symbol):
  features -> RADAR/FLOW/LIQUIDITY/QUANT/MACRO/MEMORY -> PREDICTOR -> HUNTER (tier+EV) -> ARBITER ->
  SURVIVOR (veto/size) -> EXECUTION plan -> SimExchange (paper) -> position management.
"""
from __future__ import annotations
import json, logging, math, os, time
import numpy as np
from .config import Config
from .data.quality import DataQuality
from .exec.sim import SimExchange
from .memory.store import Store
from .models.forecast import ForecastEngine
from .research.features import FeatureEngine, FEATURE_NAMES, cross_venue
from .risk.survivor import Survivor, Intent
from .agents.agents import (AgentRunner, Radar, Flow, Liquidity, Quant, Macro, Memory, Predictor, Hunter, ExecutionPlanner, Arbiter, TIERS)

log = logging.getLogger("predator.engine")


class PredatorEngine:
    def __init__(self, cfg: Config, store: Store | None = None, disabled_groups=(), segments=None, survivor_audit_path=None,
                 model_dir=None, prop_guard=None, quiet=True, pooled_model=False):
        self.cfg = cfg; self.store = store or Store(":memory:"); self.p = cfg.primary_venue
        self.fe = {(v, s): FeatureEngine(cfg.horizon_s) for v in cfg.venues for s in cfg.symbols}
        self.quality = DataQuality(cfg.stale_seconds)
        self.sim = SimExchange(cfg, on_fill=self._on_fill)
        self.survivor = Survivor(cfg, audit_path=survivor_audit_path if survivor_audit_path is not None else cfg.audit_path, prop_guard=prop_guard)
        if pooled_model:   # one model pooled across symbols (3x the labels; features are scale-free), labels tracked per symbol
            shared = ForecastEngine(cfg, disabled_groups, registry_path=(os.path.join(model_dir, "pooled") if model_dir else None)); self.forecasters = {s: shared for s in cfg.symbols}
        else:
            self.forecasters = {s: ForecastEngine(cfg, disabled_groups, registry_path=(os.path.join(model_dir, s) if model_dir else None)) for s in cfg.symbols}
        self.radar, self.flow, self.liquidity, self.quant = Radar(), Flow(), Liquidity(), Quant()
        self.macro = Macro(cfg.event_calendar_path); self.memory = Memory(); self.predictor = Predictor(self.forecasters)
        self.hunter = Hunter(cfg); self.planner = ExecutionPlanner(cfg); self.arbiter = Arbiter(cfg)
        self.agents = {a.name: AgentRunner(a) for a in (self.radar, self.flow, self.liquidity, self.quant, self.macro, self.memory, self.predictor, self.hunter, self.arbiter)}
        self.next_tick = {s: 0.0 for s in cfg.symbols}; self.last_sec_resolved = {s: -1 for s in cfg.symbols}
        self.book_ok = {s: False for s in cfg.symbols}; self.last_ts = 0.0; self.segments = segments or []
        self.trades = {}              # live trade state machine per symbol
        self.manual_pause = False; self.shutdown_requested = False; self.restart_requested = False
        self.latest = {s: {} for s in cfg.symbols}; self.opps = []; self.trade_log = []; self.equity_curve = []; self.last_equity_ts = -1e18
        self.alert_hooks = []; self.label_hooks = []; self.alert_log = []; self.cooldown_until = {}; self.n_events = 0; self.dropped = 0
        self.segment_pnl = {}; self.liq_seen = 0; self.last_surv_ts = -1e18; self.halted_flat_done = False
        self.regime = {s: "UNKNOWN" for s in cfg.symbols}; self.exec_slip_pending = []

    # ------------------------------------------------------------------ utilities
    def segment(self, ts):
        for a, b, name in self.segments:
            if a <= ts < b: return name
        return "live" if not self.segments else "after"

    def trading_enabled(self, ts):
        if self.manual_pause: return False
        if self.segments and self.segment(ts) in ("train", "after"): return False
        return self.survivor.can_trade()

    def alert(self, kind, msg, data=None, level="INFO"):
        rec = {"ts": self.last_ts, "kind": kind, "msg": msg, "level": level}; self.alert_log.append(rec); self.alert_log = self.alert_log[-500:]
        self.store.put("system_events", {"ts": self.last_ts, "level": level, "kind": kind, "message": msg})
        for h in self.alert_hooks:
            try: h(kind, msg, data or {})
            except Exception: log.exception("alert hook failed")

    # ------------------------------------------------------------------ event ingestion
    def on_event(self, ev):
        k = ev.get("kind"); ts = ev["ts"]; v = ev["venue"]; s = ev["symbol"]; self.n_events += 1
        if ts > self.last_ts: self.last_ts = ts
        key = (v, s)
        if key not in self.fe: return
        fe = self.fe[key]; prim = (v == self.p)
        if k == "gap":
            self.quality.problem(key, ts, "gaps" if "desync" not in ev.get("reason", "") else "resyncs")
            if prim: self.book_ok[s] = False
            self.alert("data_gap", f"{v} {s}: {ev.get('reason')}", level="WARN"); return
        if k == "trade":
            self.quality.msg(key, ts, "trade"); fe.on_trade(ts, ev["price"], ev["qty"], ev["side"])
            if prim: self.sim.on_trade(s, ts, ev["price"], ev["qty"], ev["side"])
        elif k == "book":
            self.quality.msg(key, ts, "book"); fe.on_book(ts, ev["bids"], ev["asks"])
            if prim:
                self.book_ok[s] = True; self.sim.on_book(s, ts, ev["bids"], ev["asks"]); self._manage(s, ts)
                if ts >= self.next_tick[s]: self.next_tick[s] = ts + self.cfg.decision_interval_s; self._tick(s, ts)
        elif k == "mark":
            fe.on_mark(ts, ev.get("mark"), ev.get("index"), ev.get("funding"))
            if prim: self.sim.on_mark(s, ts, ev.get("mark"), ev.get("funding"), ev.get("next_funding_ts"))
        elif k == "liq":
            fe.on_liq(ts, ev["side"], ev["qty"], ev["price"])
            if prim and ev["qty"] * ev["price"] > 5e4: self.alert("liquidation", f"{s} forced {ev['side']} ${ev['qty'] * ev['price']:,.0f}", level="INFO")
        if ts - self.last_surv_ts >= 1.0: self._survivor_tick(ts)

    def advance(self, now):
        """Wall-clock heartbeat for live mode: lets SURVIVOR see stale feeds even when no events arrive."""
        if now > self.last_ts: self.last_ts = now
        self._survivor_tick(now)

    # ------------------------------------------------------------------ SURVIVOR monitoring
    def health(self, ts):
        return {s: self.quality.score((self.p, s), ts) for s in self.cfg.symbols}

    def _positions_notional(self):
        out = {}
        for s, p in self.sim.positions.items():
            if p.qty: out[s] = p.qty * self.sim.mids.get(s, p.entry)
        return out

    def _survivor_tick(self, ts):
        self.last_surv_ts = ts
        eq = self.sim.equity; pos = self._positions_notional()
        slip = None
        if self.exec_slip_pending: slip = float(np.mean(self.exec_slip_pending)); self.exec_slip_pending = []
        acts = self.survivor.update(ts, eq, pos, self.health(ts), exec_slip_bps=slip)
        for a in acts:
            if a == "FLATTEN": self.flatten_all(ts, "SURVIVOR")
            elif a == "HALT": self.alert("risk_halt", "SURVIVOR HALT: " + self.survivor.reason, level="CRITICAL")
            elif a == "PAUSE": self.alert("risk_pause", "SURVIVOR PAUSE: " + self.survivor.reason, level="CRITICAL")
            elif a.startswith("WARN:"): self.alert("risk_warning", a[5:], level="WARN")
        if self.survivor.state != "ACTIVE" and (self.sim.positions or self.sim.open_ids) and not acts: self.flatten_all(ts, "SURVIVOR-state")
        if ts - self.last_equity_ts >= 5.0:
            self.last_equity_ts = ts; un = self.sim.unrealized(); sn = self.survivor.snapshot()
            self.equity_curve.append((ts, eq)); gross = sum(abs(v) for v in pos.values())
            self.store.put("equity", {"ts": ts, "equity": eq, "cash": self.sim.cash, "unrealized": un, "drawdown": sn["drawdown"], "daily_pnl": sn["daily_pnl"], "exposure": gross})

    def flatten_all(self, ts, why):
        for s in list(self.sim.positions): self._exit(s, ts, "flatten:" + why)
        for oid in list(self.sim.open_ids):
            o = self.sim.orders[oid]
            if not o.reduce_only: self.sim.cancel(oid, ts)

    # ------------------------------------------------------------------ decision tick
    def _resolve_labels(self, s, ts, fe, f):
        fc = self.forecasters[s]; last = self.last_sec_resolved[s]
        bars = [b for b in fe.bars if b["sec"] > last and b["mid"]]
        if bars:
            hi = max(b["mid"] for b in bars); lo = min(b["mid"] for b in bars); self.last_sec_resolved[s] = bars[-1]["sec"]
            done = fc.resolve(ts, hi, lo, bars[-1]["mid"], symbol=s)
            for pd, y, age in done:
                reg = pd.get("regime", "UNKNOWN"); self.memory.learn(pd["x"], y, reg)
                pr = pd["pred"]
                if fc.n_labels % 2 == 0:
                    self.store.put("outcomes", {"ts": ts, "symbol": s, "regime": reg, "version": pr.version if pr else 0, "p_up": float(pr.probs[0]) if pr else None,
                                                "p_down": float(pr.probs[1]) if pr else None, "p_flat": float(pr.probs[2]) if pr else None,
                                                "confidence": float(1 - pr.uncertainty) if pr else None, "y": y, "age_s": age, "vec": [round(float(v), 3) for v in pd["x"]]})
                for h in self.label_hooks: h(s, pd, y, age)
            for kind, v, why in fc.events:
                self.store.put("model_versions", {"ts": ts, "symbol": s, "event": kind, "version": v, "reason": why}); self.alert("model_" + kind, f"{s}: {kind} v{v} — {why}", level="INFO")
            fc.events = []

    def _tick(self, s, ts):
        fe = self.fe[(self.p, s)]; res = fe.compute(ts)
        if res is None: return
        f, meta = res
        cross_venue(fe, [self.fe[(v, s)] for v in self.cfg.venues if v != self.p], f)
        self._resolve_labels(s, ts, fe, f)
        x = np.array([f[n] for n in FEATURE_NAMES], float)
        dq = self.quality.score((self.p, s), ts); stale = self.quality.is_stale((self.p, s), ts) or not self.book_ok[s]
        ctx = {"ts": ts, "symbol": s, "f": f, "meta": meta, "x": x, "data_quality": dq, "trading_enabled": self.trading_enabled(ts), "notional": min(self.sim.equity * self.cfg.max_gross_exposure, 5000.0)}
        A = self.agents
        ctx["radar"] = A["RADAR"](ctx); ctx["flow"] = A["FLOW"](ctx); ctx["liq"] = A["LIQUIDITY"](ctx); ctx["quant"] = A["QUANT"](ctx); ctx["macro"] = A["MACRO"](ctx)
        if ctx["quant"]: self.regime[s] = ctx["quant"]["regime"]
        ctx["regime"] = self.regime[s]; ctx["mem"] = A["MEMORY"](ctx); pred = A["PREDICTOR"](ctx); ctx["pred"] = pred
        outputs = {k: ctx[k2] for k, k2 in (("RADAR", "radar"), ("FLOW", "flow"), ("LIQUIDITY", "liq"), ("QUANT", "quant"), ("PREDICTOR", "pred"))}
        if pred is not None: self.forecasters[s].register(ts, x, meta["mid"], pred.w_bps, pred, ctx.get("live_p"), symbol=s); self.forecasters[s].pending[-1]["regime"] = self.regime[s]
        hunt = None
        if all(outputs.get(k) is not None for k in ("RADAR", "FLOW", "LIQUIDITY", "QUANT", "PREDICTOR")) and ctx["macro"] is not None:
            ctx["mem"] = ctx["mem"] or {"similar": None}; hunt = A["HUNTER"](ctx)
        if stale and hunt is not None: hunt["reasons"].append("stale/invalid book"); hunt["tier"] = "REJECTED"
        decision = A["ARBITER"].agent.decide(ctx, hunt, outputs); self.arbiter.decisions = self.arbiter.decisions
        lat = self.latest[s]
        lat.update({"ts": ts, "mid": meta["mid"], "regime": self.regime[s], "features": {k: round(float(v), 4) for k, v in f.items()}, "radar": ctx["radar"], "flow": ctx["flow"],
                    "liquidity": ctx["liq"], "quant": ctx["quant"], "macro": ctx["macro"], "pred": pred.to_dict() if pred else None, "hunter": None, "decision": decision, "data_quality": dq})
        if hunt:
            lat["hunter"] = {"tier": hunt["tier"], "reasons": hunt["reasons"], "oqi": hunt["oqi"], "candidate": hunt["candidate"]}
            self._record_opportunity(s, ts, hunt, decision)
        if decision["action"] == "TRADE" and hunt: self._enter(s, ts, hunt, meta, ctx)

    def _record_opportunity(self, s, ts, hunt, decision):
        t = hunt["tier"]; c = hunt["candidate"]
        keep = t != "OBSERVED" or (int(ts) % 60 == 0)
        if not keep: return
        rec = {"ts": ts, "symbol": s, "tier": t, "side": c["side"], "ev_bps": c["ev_bps"], "ev_lcb_bps": c["ev_lcb_bps"], "p_target": c["p_target"], "p_stop": c["p_stop"], "oqi": hunt["oqi"],
               "reasons": hunt["reasons"] + (decision["reasons"] if decision["action"] == "WAIT" and t == "EXECUTABLE" else []), "executed": 0}
        self.opps.append(rec); self.opps = self.opps[-300:]
        if t in ("EXECUTABLE", "HIGH_QUALITY", "REJECTED", "POTENTIAL") and t != "POTENTIAL" or int(ts) % 30 == 0: self.store.put("opportunities", {**rec, "payload": {"w_bps": c["w_bps"]}})
        if t == "EXECUTABLE" and decision["action"] == "WAIT": pass

    # ------------------------------------------------------------------ entry / management
    def _enter(self, s, ts, hunt, meta, ctx):
        if s in self.trades or self.sim.qty(s) != 0: return
        cand = hunt["candidate"]; plan = self.planner.plan(cand, meta, s)
        eq = self.sim.equity; pos = self._positions_notional(); pend = self.sim.pending_entry_notional()
        liq = ctx["liq"]; sig_ratio = meta["sigma_1s_bps"] / max(1e-9, (self.fe[(self.p, s)].sigma_1s_bps(600) or meta["sigma_1s_bps"]))
        it = Intent(s, plan["side"], 1e9, plan["entry"], plan["stop"])
        ok, reason, qty = self.survivor.check(ts, it, eq, pos, pend, {"data_quality": ctx["data_quality"], "sigma_ratio": sig_ratio, "depth_ratio": liq["depth_ratio"], "stale": not self.book_ok[s]})
        if not ok:
            self.alert("veto", f"SURVIVOR veto {s}: {reason}", level="INFO"); self._mark_last_opp("SURVIVOR veto: " + reason); return
        qty = self.planner.lot(s, qty)
        if qty <= 0: return
        o = self.sim.submit(s, plan["side"], qty, "LIMIT", price=plan["entry"], tag="entry", ts=ts, group=f"{s}:entry")
        self.trades[s] = {"symbol": s, "side": plan["side"], "plan": plan, "qty": qty, "entry_oid": o.oid, "submit_ts": ts, "state": "ENTRY_PENDING", "bracket": False,
                          "regime": self.regime[s], "oqi": hunt["oqi"], "ev_bps": cand["ev_bps"], "segment": self.segment(ts), "opened_ts": None, "p_target": cand["p_target"], "p_stop": cand["p_stop"]}
        self.arbiter.last_trade[s] = ts
        self._mark_last_opp("submitted", executed=1)
        self.alert("opportunity", f"EXECUTABLE {s} {plan['side']} EV={cand['ev_bps']:.2f}bps P(tgt)={cand['p_target']:.2f} P(stop)={cand['p_stop']:.2f} OQI={hunt['oqi']:.2f}", {"symbol": s})

    def _mark_last_opp(self, note, executed=0):
        if self.opps:
            self.opps[-1]["executed"] = executed
            if note and note not in self.opps[-1]["reasons"]: self.opps[-1]["reasons"] = self.opps[-1]["reasons"] + [note]

    def _exit(self, s, ts, tag):
        t = self.trades.get(s)
        if self.sim.qty(s) == 0: return
        for o in self.sim.open_orders(s):
            if o.group not in ("flatten",): self.sim.cancel(o.oid, ts)
        if not any(o.group == "flatten" for o in self.sim.open_orders(s)):
            q = self.sim.qty(s); self.sim.submit(s, "SELL" if q > 0 else "BUY", abs(q), "MARKET", reduce_only=True, tag=tag, ts=ts, group="flatten")
        if t: t["state"] = "EXITING"; t["exit_tag"] = tag

    def _manage(self, s, ts):
        t = self.trades.get(s)
        if not t: return
        if t["state"] == "ENTRY_PENDING":
            eo = self.sim.orders[t["entry_oid"]]
            if eo.status in ("REJECTED", "CANCELED") and eo.filled == 0:
                self.alert("entry_expired", f"{s} entry {eo.status.lower()} ({eo.reason or 'timeout'})"); self.trades.pop(s, None)
            elif ts - t["submit_ts"] >= t["plan"]["entry_timeout_s"] and eo.status in ("ACCEPTED", "PARTIAL", "SUBMITTED") and eo.cancel_at is None: self.sim.cancel(eo.oid, ts)
        elif t["state"] == "OPEN":
            if t["opened_ts"] and ts - t["opened_ts"] >= t["plan"]["max_hold_s"]: self._exit(s, ts, "timeout")
        elif t["state"] == "EXITING":
            if self.sim.qty(s) == 0: pass
        if t and t["state"] == "OPEN" and self.sim.qty(s) == 0: self._close_out(s, ts)

    def _on_fill(self, fill):
        s = fill["symbol"]; t = self.trades.get(s); ts = fill["ts"]
        self.store.put("fills", {"ts": ts, "symbol": s, "side": fill["side"], "qty": fill["qty"], "px": fill["px"], "fee": fill["fee"], "taker": int(fill["taker"]), "slip": fill["slip"], "tag": fill["tag"]})
        if fill["taker"] and fill["ref_px"]: self.exec_slip_pending.append(max(0.0, fill["slip"] / (fill["qty"] * fill["ref_px"]) * 1e4))
        if t is None: return
        if fill["tag"] == "entry" and t["state"] in ("ENTRY_PENDING",):
            t["state"] = "OPEN"; t["opened_ts"] = ts
            if not t["bracket"]:
                t["bracket"] = True; pl = t["plan"]; opp = "SELL" if t["side"] == "BUY" else "BUY"
                self.sim.submit(s, opp, t["qty"], "STOP_MARKET", price=pl["stop"], reduce_only=True, tag="stop", ts=ts, group=f"{s}:exit")
                self.sim.submit(s, opp, t["qty"], "LIMIT", price=pl["target"], reduce_only=True, tag="target", ts=ts, group=f"{s}:exit")
            self.alert("trade_open", f"PAPER OPEN {s} {t['side']} qty={fill['qty']} @ {fill['px']:.4f}", {"symbol": s})
        if abs(fill["pos_after"]) < 1e-12 and t["state"] in ("OPEN", "EXITING"): self._close_out(s, ts, fill["tag"])

    def _close_out(self, s, ts, tag=None):
        t = self.trades.pop(s, None)
        if not t: return
        for o in self.sim.open_orders(s): self.sim.cancel(o.oid, ts)
        ct = self.sim.closed_trades[-1] if self.sim.closed_trades else None
        if ct is None or ct["symbol"] != s: return
        tg = (tag or t.get("exit_tag") or "closed").split("|")[0]; reason = {"stop": "STOP", "target": "TARGET", "timeout": "TIMEOUT"}.get(tg, tg.upper())
        rec = {"symbol": s, "side": t["side"], "qty": t["qty"], "opened_ts": ct["opened_ts"], "closed_ts": ts, "gross": ct["realized"], "fees": ct["fees"], "funding": ct["funding"],
               "slippage": ct["slippage"], "net": ct["net"], "reason": reason, "regime": t["regime"], "oqi": t["oqi"], "segment": self.segment(ts), "ev_bps": t["ev_bps"], "p_target": t["p_target"]}
        self.trade_log.append(rec)
        self.store.put("trades", {"ts_open": rec["opened_ts"], "ts_close": ts, "symbol": s, "side": t["side"], "qty": t["qty"], "entry": 0.0, "exit": 0.0, "gross": rec["gross"], "fees": rec["fees"],
                                 "funding": rec["funding"], "slippage": rec["slippage"], "net": rec["net"], "reason": reason, "regime": t["regime"], "oqi": t["oqi"], "payload": {"segment": rec["segment"]}})
        self.alert("trade_close", f"PAPER CLOSE {s} {reason} net=${rec['net']:.3f}", rec)

    # ------------------------------------------------------------------ introspection
    def stats(self):
        tl = self.trade_log; n = len(tl); wins = [x["net"] for x in tl if x["net"] > 0]; losses = [-x["net"] for x in tl if x["net"] <= 0]
        return {"trades": n, "win_rate": len(wins) / n if n else None, "net": sum(x["net"] for x in tl), "profit_factor": (sum(wins) / sum(losses)) if losses and sum(losses) > 0 else None,
                "fees": sum(x["fees"] for x in tl), "funding": sum(x["funding"] for x in tl)}

    def snapshot(self):
        sn = self.survivor.snapshot(); pos = []
        for s, p in self.sim.positions.items():
            mid = self.sim.mids.get(s, p.entry); pos.append({"symbol": s, "side": "BUY" if p.qty > 0 else "SELL", "qty": abs(p.qty), "entry": p.entry, "mark": mid, "upnl": (mid - p.entry) * p.qty})
        return {"ts": self.last_ts, "mode": "PAPER", "equity": self.sim.equity, "cash": self.sim.cash, "initial": self.cfg.initial_capital, "unrealized": self.sim.unrealized(),
                "positions": pos, "risk": sn, "stats": self.stats(), "paused": self.manual_pause, "survivor_state": self.survivor.state,
                "symbols": {s: {k: v for k, v in d.items() if k != "features"} | {"features": d.get("features", {})} for s, d in self.latest.items()},
                "opportunities": self.opps[-30:], "tiers": dict(self.hunter.counts), "agents": [a.stats() for a in self.agents.values()],
                "quality": self.quality.snapshot(self.last_ts), "models": {("pooled" if len({id(f) for f in self.forecasters.values()}) == 1 else s): fc.diagnostics() for s, fc in self.forecasters.items()},
                "open_orders": [{"symbol": o.symbol, "side": o.side, "type": o.otype, "qty": o.qty, "price": o.price, "status": o.status, "tag": o.tag} for o in self.sim.open_orders()],
                "costs": {"fees": self.sim.fees_paid, "funding": self.sim.funding_paid, "slippage": self.sim.slippage_paid}, "events": self.n_events,
                "recent_trades": self.trade_log[-20:], "alerts": self.alert_log[-30:], "equity_curve": self.equity_curve[-600:]}
