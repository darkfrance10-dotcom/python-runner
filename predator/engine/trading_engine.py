"""Event-driven paper trading engine. Uses EVENT time (not wall clock) so live == replay/backtest.
Never touches an exchange order API: all execution goes through PaperExecutor."""
import asyncio, json, logging, time
from collections import deque
from engine.portfolio import Portfolio
from execution.paper_executor import PaperExecutor, Order, Book, new_client_id
from intelligence.features import FeatureEngine
from intelligence.regime_detection import RegimeDetector
from intelligence.prediction_engine import PredictionEngine
from intelligence.signal_engine import DecisionEngine, DecisionParams
from risk.risk_manager import RiskManager
from backtesting.performance import full_report, format_report
from telegram_ui import notifications as N

log = logging.getLogger("predator.engine")


class TradingEngine:
    def __init__(self, portfolio: Portfolio, risk: RiskManager, symbols, notifier=None, executor=None,
                 params: DecisionParams = None, regime_min_samples=2000, decision_every=5.0, data_ok=lambda: True,
                 model_dir="data/models", horizons=(60, 300), pred_db=":memory:", max_position_pct=None):
        self.pf, self.risk, self.symbols = portfolio, risk, [s.upper() for s in symbols]
        self.notify = notifier.put if notifier else (lambda t: None)
        self.ex = executor or PaperExecutor()
        self.feat = FeatureEngine()
        self.regime = {s: RegimeDetector(min_samples=regime_min_samples, model_dir=model_dir) for s in self.symbols}
        self.pred = PredictionEngine(horizons=horizons, db_path=pred_db)
        self.dec = DecisionEngine(params)
        self.every, self.data_ok = decision_every, data_ok
        self.max_pos_pct = max_position_pct or risk.l.max_position_pct
        self.now, self.last_tick = 0.0, 0.0
        self.mids = {}
        self.marks, self.last_decision, self.last_feat, self.last_fc, self.last_regime = {}, {}, {}, {}, {}
        self.meta, self.entry_orders, self.exit_orders = {}, {}, {}
        self.curve, self.last_curve = deque(maxlen=200000), 0.0
        self.errors = deque(maxlen=50)
        self.alerted, self.warned = {}, set()
        self.stop_event = asyncio.Event()
        self.restart_requested = False
        self.day = None
        self._init_db()

    # ----------------------------------------------------------- persistence
    def _init_db(self):
        db = self.pf.db
        db.execute("CREATE TABLE IF NOT EXISTS pos_meta(sym TEXT PRIMARY KEY, j TEXT)")
        db.execute("""CREATE TABLE IF NOT EXISTS trades(sym TEXT, entry_ts REAL, exit_ts REAL, entry_px REAL, exit_px REAL,
            qty REAL, net_pnl REAL, fees REAL, slip REAL, reason TEXT, exit_reason TEXT, regime TEXT)""")
        db.execute("CREATE TABLE IF NOT EXISTS equity(ts REAL, eq REAL)")
        for sym, j in db.execute("SELECT sym, j FROM pos_meta").fetchall():
            if sym in self.pf.pos:
                self.meta[sym] = json.loads(j)           # restart: position meta restored; positions come from fills
            else:
                db.execute("DELETE FROM pos_meta WHERE sym=?", (sym,))
        db.commit()
        self.curve.extend(self.pf.db.execute("SELECT ts, eq FROM equity ORDER BY ts").fetchall())

    def _save_meta(self, sym):
        self.pf.db.execute("INSERT OR REPLACE INTO pos_meta VALUES(?,?)", (sym, json.dumps(self.meta[sym])))
        self.pf.db.commit()

    # ----------------------------------------------------------- event intake
    def on_event(self, ev):
        self.now = max(self.now, ev.ts)
        if ev.symbol not in self.symbols:
            return
        self.feat.on_event(ev)
        if ev.kind == "book" and ev.data["bids"] and ev.data["asks"]:
            b = Book(ev.symbol, ev.ts, ev.data["bids"], ev.data["asks"])
            self.marks[ev.symbol] = b.bids[0][0]                 # mark at bid: conservative liquidation value
            for f in self.ex.on_book(b):
                self._on_fill(f)
        if self.now - self.last_tick >= self.every:
            self.last_tick = self.now
            try:
                self.tick()
            except Exception as e:
                self._error(e)

    def _error(self, e):
        log.exception("engine error")
        self.errors.append(time.time())
        self.notify(f"ENGINE ERROR: {type(e).__name__}: {str(e)[:150]}")
        recent = [t for t in self.errors if time.time() - t < 300]
        if len(recent) >= 10 and not self.risk.halted_reason:
            self.risk.halted_reason = "error storm (emergency halt)"
            self.notify("EMERGENCY HALT: 10 engine errors in 5 minutes. New entries blocked.")

    # ----------------------------------------------------------- fills
    def _on_fill(self, f):
        try:
            self.pf.apply_fill(f)
        except ValueError as e:
            self.ex.cancel(f.order_id)
            log.warning("fill rejected: %s", e)
            return
        sym = f.symbol
        if f.side == "buy":
            m = self.meta.get(sym)
            if m is None:
                d = self.entry_orders.get(f.order_id)
                if not d:
                    return
                sig = self.last_feat.get(sym, {})
                sl = f.price * (1 - d.stop_bps / 1e4)
                tp = f.price * (1 + d.tp_bps / 1e4)
                self.meta[sym] = {"entry_ts": f.ts, "stop_px": sl, "tp_px": tp, "reason": d.reason, "regime": d.regime,
                                  "fees": 0.0, "slip": 0.0, "qty": 0.0, "cost": 0.0, "realized0": self.pf.realized,
                                  "signal_px": sig.get("ask", f.price), "stop_bps": d.stop_bps}
                self.notify(N.fmt_open(sym, sig.get("ask", f.price), d, f.price, f.qty, f.fee, f.slippage_cost,
                                       self.pf.equity(self.marks, self.now), sl, tp))
            m = self.meta[sym]
            m["fees"] += f.fee; m["slip"] += f.slippage_cost; m["qty"] += f.qty; m["cost"] += f.qty * f.price
            self._save_meta(sym)
        else:
            m = self.meta.get(sym)
            if m is None:
                return
            m["fees"] += f.fee; m["slip"] += f.slippage_cost
            m.setdefault("exit_qty", 0.0); m.setdefault("exit_val", 0.0)
            m["exit_qty"] += f.qty; m["exit_val"] += f.qty * f.price
            if sym not in self.pf.pos:                            # fully closed
                net = self.pf.realized - m["realized0"]
                entry_px = m["cost"] / m["qty"] if m["qty"] else 0.0
                exit_px = m["exit_val"] / m["exit_qty"]
                reason = m.get("exit_reason", "exit")
                self.pf.db.execute("INSERT INTO trades VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                                   (sym, m["entry_ts"], f.ts, entry_px, exit_px, m["qty"], net, m["fees"], m["slip"],
                                    m["reason"], reason, m["regime"]))
                self.pf.db.execute("DELETE FROM pos_meta WHERE sym=?", (sym,))
                self.pf.db.commit()
                self.notify(N.fmt_close(sym, exit_px, net, m["fees"], m["slip"], reason, entry_px, f.ts - m["entry_ts"]))
                del self.meta[sym]
                self.exit_orders.pop(sym, None)
            else:
                self._save_meta(sym)

    # ----------------------------------------------------------- decision loop
    def tick(self):
        self._daily_rollover()
        eq = self.risk.evaluate(self.pf, self.marks) if self.marks else self.pf.initial
        self.pf.equity(self.marks, self.now)
        if self.now - self.last_curve >= 60:
            self.last_curve = self.now
            self.curve.append((self.now, eq))
            self.pf.db.execute("INSERT INTO equity VALUES(?,?)", (self.now, eq))
        self._risk_alerts()
        for sym in self.symbols:
            f = self.feat.snapshot(sym, self.now)
            if not f:
                continue
            self.last_feat[sym] = f
            self.mids[sym] = f["mid"]
            reg, rconf = self.regime[sym].update(f)
            self.last_regime[sym] = (reg, rconf)
            fcs = self.pred.forecast(f, self.now, reg)
            self.last_fc[sym] = fcs
            self._alerts(sym, f, fcs)
            if sym in self.pf.pos:
                self._manage(sym, f, fcs, reg)
            else:
                self._consider_entry(sym, f, fcs, reg, rconf, eq)
        self.pred.resolve(self.now, self.mids)

    def _consider_entry(self, sym, f, fcs, reg, rconf, eq):
        if any(o.symbol == sym and o.side == "buy" for o in self.ex.open_orders(sym)):
            return
        d = self.dec.decide_entry(f, fcs, self.pred, reg, rconf, eq, self.pf.cash, self.max_pos_pct)
        self.last_decision[sym] = d
        if d.action != "enter":
            return
        if not self.data_ok():
            d.action, d.reason = "none", "rejected: market data stale"
            return
        ok, why = self.risk.check_order(self.pf, "buy", sym, d.qty, d.limit_px, self.marks)
        if not ok:
            d.action, d.reason = "none", f"rejected by risk engine: {why}"
            return
        o = Order(new_client_id(), sym, "buy", d.qty, "limit", d.limit_px, expire_ts=self.now + 5)
        self.ex.submit(o, self.now)
        self.entry_orders[o.client_id] = d
        self.notify(f"OPPORTUNITY {sym}: {d.reason}; submitting SIMULATED limit buy ${d.notional:.2f}")

    def _manage(self, sym, f, fcs, reg):
        m = self.meta.get(sym)
        if not m or any(o.symbol == sym and o.side == "sell" for o in self.ex.open_orders(sym)):
            return
        reason = self.dec.exit_reason(f, fcs, self.pred, m, self.now, reg)
        if reason:
            self._exit(sym, reason)

    def _exit(self, sym, reason):
        for o in self.ex.open_orders(sym):
            if o.side == "buy":
                self.ex.cancel(o.client_id)
        q = self.pf.pos.get(sym, [0])[0]
        if q <= 0:
            return
        if sym in self.meta:
            self.meta[sym]["exit_reason"] = reason
        self.ex.submit(Order(new_client_id(), sym, "sell", q, "market"), self.now)

    # ----------------------------------------------------------- alerts / reports
    def _rate_ok(self, key, every=600):
        if self.now - self.alerted.get(key, -1e18) >= every:
            self.alerted[key] = self.now
            return True
        return False

    def _alerts(self, sym, f, fcs):
        pc = fcs[300]["forced"].meta.get("p_cascade", 0)
        if pc > 0.7 and self._rate_ok(("casc", sym)):
            self.notify(f"ALERT {sym}: liquidation cascade suspected (p={pc:.0%}); sell-liq ratio {f['liq_sell_ratio']:.1f}x, Hawkes n={f['hawkes_n']:.2f}")
        if abs(f["depth_imb"]) > 0.7 and f["flicker"] > 0.02 and self._rate_ok(("liq", sym)):
            self.notify(f"ALERT {sym}: liquidity imbalance {f['depth_imb']:+.0%} with high depth flicker {f['flicker']:.3f}")
        if f["spread_bps"] > 15 and self._rate_ok(("spr", sym)):
            self.notify(f"ALERT {sym}: abnormal spread {f['spread_bps']:.1f} bps")

    def _risk_alerts(self):
        l, pf = self.risk.l, self.pf
        eq = pf.equity(self.marks, self.now)
        checks = {"drawdown": pf.max_dd >= 0.8 * l.max_drawdown_pct,
                  "daily": (pf.day_start_equity - eq) / pf.day_start_equity >= 0.8 * l.max_daily_loss_pct,
                  "streak": RiskManager._streak(pf) >= l.max_consecutive_losses - 1}
        for k, hit in checks.items():
            if hit and k not in self.warned:
                self.warned.add(k)
                self.notify(f"RISK WARNING: approaching {k} limit (SIMULATED account)")
            elif not hit:
                self.warned.discard(k)
        if self.risk.halted_reason and "halt" not in self.warned:
            self.warned.add("halt")
            self.notify(f"TRADING HALTED: {self.risk.halted_reason}. Open positions still managed; new entries blocked.")

    def _daily_rollover(self):
        day = time.strftime("%Y%m%d", time.gmtime(self.now))
        if self.day and day != self.day:
            self.notify(self.report("daily"))
        self.day = day

    def trades(self, since=0.0):
        cols = "sym entry_ts exit_ts entry_px exit_px qty net_pnl fees slip reason exit_reason regime".split()
        return [dict(zip(cols, r)) for r in self.pf.db.execute(
            "SELECT * FROM trades WHERE exit_ts>=? ORDER BY exit_ts", (since,)).fetchall()]

    def report(self, kind="all"):
        span = {"daily": 86400, "weekly": 7 * 86400}.get(kind)
        since = self.now - span if span else 0.0
        curve = [c for c in self.curve if c[0] >= since]
        start = curve[0][1] if curve else self.pf.initial
        m = full_report(curve, self.trades(since), start)
        return format_report(m, {"daily": "DAILY REPORT (24h)", "weekly": "WEEKLY REPORT (7d)"}.get(kind, "PERFORMANCE (all time)"))

    # ----------------------------------------------------------- remote control
    def close_all(self):
        self.risk.paused = True
        n = 0
        for sym in list(self.pf.pos):
            self._exit(sym, "manual /closeall")
            n += 1
        return f"SIMULATED close-all submitted for {n} position(s); new entries paused (use /resume)."

    def request_shutdown(self, restart=False):
        self.restart_requested = restart
        self.stop_event.set()
        return "Graceful restart requested." if restart else "Graceful shutdown requested."

    # ----------------------------------------------------------- explanations for Telegram
    def status(self):
        regs = ", ".join(f"{s}:{r[0]}" for s, r in self.last_regime.items()) or "warming up"
        trusted = [f"{n}@{h}s" for h in self.pred.horizons for n in ("ofi", "forced") if self.pred.trusted(h, n)]
        return {"regime": regs, "intelligence": "ACTIVE, trusted: " + (", ".join(trusted) or "none yet (no model has beaten baseline)")}

    def explain(self, kind, sym=None):
        syms = [sym.upper()] if sym else self.symbols
        out = []
        for s in syms:
            f, fc, d = self.last_feat.get(s), self.last_fc.get(s), self.last_decision.get(s)
            if not f:
                out.append(f"{s}: warming up (collecting data; no analysis yet)")
                continue
            reg = self.last_regime.get(s, ("UNKNOWN", 0))
            if kind == "market":
                out.append(f"{s} mid {f['mid']:,.2f} | spread {f['spread_bps']:.1f}bps | vol(1s) {f['vol_1s'] * 1e4:.2f}bps\n"
                           f"regime {reg[0]} ({reg[1]:.0%}) | funding z {f['funding_z']:+.1f} | OI 5m {f['oi_chg_5m']:+.2%}\n"
                           f"flow: OFI {f['ofi_norm']:+.1f}, trade imb {f['trade_imb']:+.2f}, depth imb {f['depth_imb']:+.2f}, entropy {f['flow_entropy']:.2f}")
            elif kind == "analysis":
                unusual = [t for c, t in [(f["liq_sell_ratio"] > 3, f"sell-liquidations {f['liq_sell_ratio']:.1f}x baseline"),
                                          (f["hawkes_n"] > 0.7, f"self-exciting trade flow (n={f['hawkes_n']:.2f})"),
                                          (f["flicker"] > 0.02, f"vanishing depth (flicker {f['flicker']:.3f})"),
                                          (abs(f["funding_z"]) > 2, f"extreme funding z={f['funding_z']:+.1f}"),
                                          (f["spread_bps"] > 10, f"wide spread {f['spread_bps']:.1f}bps")] if c]
                lines = [f"{s} | regime {reg[0]} ({reg[1]:.0%}) | unusual: {'; '.join(unusual) or 'nothing notable'}"]
                for n, x in fc[300].items():
                    lines.append(f"  {n}: up {x.p_up:.0%} / down {x.p_down:.0%} / flat {x.p_flat:.0%}, conf {x.confidence:.2f}")
                lines.append(f"  decision: {d.reason if d else 'n/a'}")
                out.append("\n".join(lines))
            elif kind == "signals":
                out.append(f"{s}: {d.action.upper() if d else 'N/A'} - {d.reason if d else 'no decision yet'}")
            elif kind == "confidence":
                parts = []
                for h in self.pred.horizons:
                    for n in ("ofi", "forced"):
                        sk, k = self.pred.skill(h, n)
                        t, ne = self.pred.significance(h, n)
                        parts.append(f"{n}@{h}s: skill vs baseline {'n/a' if sk is None else format(sk, '+.3f')}, t={t:.1f}, "
                                     f"independent samples {ne:.0f} -> {'TRUSTED' if self.pred.trusted(h, n) else 'not trusted'}")
                out.append(f"{s} confidence is an estimate; skill>0 means better than base rates.\n" + "\n".join(parts))
            elif kind == "opportunities":
                if d:
                    fails = [g for g in d.gates if not g[1]]
                    out.append(f"{s}: {'ENTRY-READY' if d.action == 'enter' else str(len(fails)) + ' gate(s) failing'}: {', '.join(g[0] for g in fails) or 'none'}")
        return "\n\n".join(out) or "No data yet."

    # ----------------------------------------------------------- runner
    async def run(self, queue):
        while not self.stop_event.is_set():
            try:
                ev = await asyncio.wait_for(queue.get(), 1.0)
            except asyncio.TimeoutError:
                continue
            self.on_event(ev)
