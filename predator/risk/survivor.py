"""SURVIVOR: independent capital-protection authority with absolute veto.

Independence: this module imports nothing from agents/, models/ or the opportunity code. It sees only
account state, data-health, and an order intent. It can veto entries, pause trading, order a flatten and halt.
Every decision is written to a tamper-evident (hash-chained) JSONL audit log.
"""
from __future__ import annotations
import hashlib, json, os, math
from collections import deque
from dataclasses import dataclass

ACTIVE, PAUSED, HALTED = "ACTIVE", "PAUSED", "HALTED"
CORR_GROUPS = [{"BTCUSDT", "ETHUSDT", "SOLUSDT"}]   # crypto majors: treat same-direction exposure as one risk bucket


class AuditLog:
    def __init__(self, path):
        self.path = path; self.prev = "GENESIS"; self.n = 0
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            if os.path.exists(path):
                with open(path) as f:
                    for line in f:
                        try: self.prev = json.loads(line)["hash"]; self.n += 1
                        except Exception: pass

    def write(self, ts, kind, data):
        rec = {"n": self.n, "ts": ts, "kind": kind, "data": data, "prev": self.prev}
        rec["hash"] = hashlib.sha256((self.prev + json.dumps({k: rec[k] for k in ("n", "ts", "kind", "data")}, sort_keys=True, default=str)).encode()).hexdigest()
        self.prev = rec["hash"]; self.n += 1
        if self.path:
            with open(self.path, "a") as f: f.write(json.dumps(rec, default=str) + "\n")
        return rec

    @staticmethod
    def verify(path):
        prev = "GENESIS"; n = 0
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                h = hashlib.sha256((prev + json.dumps({k: r[k] for k in ("n", "ts", "kind", "data")}, sort_keys=True, default=str)).encode()).hexdigest()
                if r["prev"] != prev or r["hash"] != h or r["n"] != n: return False, n
                prev = r["hash"]; n += 1
        return True, n


@dataclass
class Intent:
    symbol: str; side: str; qty: float; entry: float; stop: float; notional: float = 0.0


class Survivor:
    def __init__(self, cfg, audit_path=None, prop_guard=None):
        self.cfg = cfg; self.audit = AuditLog(audit_path if audit_path is not None else cfg.audit_path)
        self.state = ACTIVE; self.reason = ""; self.paused_until = None; self.peak = cfg.initial_capital
        self.day = None; self.day_start = cfg.initial_capital; self.warnings = set(); self.exec_slip = deque(maxlen=8)
        self.vetoes = 0; self.last_action = "NONE"; self.prop_guard = prop_guard; self.last_equity = cfg.initial_capital
        self.pending_actions = []; self.vol_ref = {}; self.depth_ref = {}

    # ---------------- helpers ----------------
    def _log(self, ts, kind, **d): return self.audit.write(ts, kind, d)

    def _roll_day(self, ts, equity):
        day = int(ts // 86400)
        if self.day is None: self.day = day; self.day_start = equity
        elif day != self.day:
            self.day = day; self.day_start = equity; self.warnings.discard("daily50"); self.warnings.discard("daily75")
            if self.state == PAUSED and self.reason.startswith("daily loss"):
                self.state = ACTIVE; self.reason = ""; self._log(ts, "auto_resume", why="new UTC day")

    def can_trade(self): return self.state == ACTIVE

    # ---------------- monitoring ----------------
    def update(self, ts, equity, positions, health=None, exec_slip_bps=None):
        """Call frequently (every tick). Returns list of actions: PAUSE / FLATTEN / HALT / WARN:<msg>."""
        actions = []; self.last_equity = equity
        self._roll_day(ts, equity); self.peak = max(self.peak, equity)
        dd = (self.peak - equity) / self.peak if self.peak > 0 else 0.0
        dl = (equity - self.day_start) / self.day_start if self.day_start > 0 else 0.0
        if self.state == ACTIVE:
            if dd >= self.cfg.max_drawdown:
                self.state = HALTED; self.reason = f"overall drawdown {dd:.2%} >= {self.cfg.max_drawdown:.2%}"
                self._log(ts, "HALT", reason=self.reason, equity=equity, peak=self.peak); actions += ["FLATTEN", "HALT"]
            elif dl <= -self.cfg.max_daily_loss:
                self.state = PAUSED; self.reason = f"daily loss {dl:.2%} <= -{self.cfg.max_daily_loss:.2%}"
                self._log(ts, "PAUSE", reason=self.reason, equity=equity); actions += ["FLATTEN", "PAUSE"]
            else:
                if dd >= 0.5 * self.cfg.max_drawdown and "dd50" not in self.warnings:
                    self.warnings.add("dd50"); actions.append(f"WARN:drawdown {dd:.2%} (50% of limit)"); self._log(ts, "warn", what="dd50", dd=dd)
                if dl <= -0.5 * self.cfg.max_daily_loss and "daily50" not in self.warnings:
                    self.warnings.add("daily50"); actions.append(f"WARN:daily loss {dl:.2%} (50% of limit)"); self._log(ts, "warn", what="daily50", dl=dl)
                if dd < 0.25 * self.cfg.max_drawdown: self.warnings.discard("dd50")
        if self.prop_guard is not None and self.state == ACTIVE:
            v = self.prop_guard(ts, equity)
            if v: self.state = HALTED; self.reason = "prop-firm rule: " + v; self._log(ts, "HALT", reason=self.reason); actions += ["FLATTEN", "HALT"]
        if exec_slip_bps is not None:
            self.exec_slip.append(exec_slip_bps)
            if self.state == ACTIVE and len(self.exec_slip) >= 8 and sum(self.exec_slip) / 8 > 12.0:
                self.state = PAUSED; self.reason = "abnormal execution cost (avg adverse slippage %.1f bps)" % (sum(self.exec_slip) / 8); self.paused_until = ts + 300
                self._log(ts, "PAUSE", reason=self.reason); actions.append("PAUSE")
        if self.state == PAUSED and self.paused_until and ts >= self.paused_until and not self.reason.startswith("daily loss"):
            self.state = ACTIVE; self.reason = ""; self.paused_until = None; self.exec_slip.clear(); self._log(ts, "auto_resume", why="cooldown elapsed")
        if health is not None and positions:
            bad = [s for s in positions if health.get(s, 0.0) < self.cfg.min_data_quality]
            if bad and "data" not in self.warnings:
                self.warnings.add("data"); actions.append(f"WARN:data quality low while positioned: {','.join(bad)}"); self._log(ts, "warn", what="data_quality", symbols=bad)
            if not bad: self.warnings.discard("data")
        self.last_action = actions[-1] if actions else "NONE"
        return actions

    # ---------------- veto + sizing ----------------
    def size_multiplier(self, equity):
        dl = (equity - self.day_start) / self.day_start if self.day_start > 0 else 0.0
        dd = (self.peak - equity) / self.peak if self.peak > 0 else 0.0
        m = 1.0
        if dl <= -0.5 * self.cfg.max_daily_loss: m *= 0.5
        if dd >= 0.5 * self.cfg.max_drawdown: m *= 0.5
        return m

    def max_qty(self, equity, entry, stop, sigma_ratio=1.0):
        dist = abs(entry - stop)
        if dist <= 0 or entry <= 0 or equity <= 0: return 0.0
        risk_cash = equity * self.cfg.risk_per_trade * self.size_multiplier(equity) / max(1.0, sigma_ratio)
        return risk_cash / dist

    def check(self, ts, it: Intent, equity, positions, pending_notional=0.0, ctx=None):
        """positions: {symbol: signed notional}. ctx: dict(data_quality, sigma_ratio, depth_ratio, stale). Returns (ok, reason, allowed_qty)."""
        ctx = ctx or {}
        def veto(r):
            self.vetoes += 1; self._log(ts, "veto", symbol=it.symbol, side=it.side, reason=r); return False, r, 0.0
        if self.state != ACTIVE: return veto(f"state={self.state}: {self.reason}")
        if ctx.get("stale"): return veto("stale market data")
        if ctx.get("data_quality", 1.0) < self.cfg.min_data_quality: return veto(f"data quality {ctx.get('data_quality'):.2f} < {self.cfg.min_data_quality}")
        if ctx.get("sigma_ratio", 1.0) > 4.0: return veto("volatility spike")
        if ctx.get("depth_ratio", 1.0) < 0.3: return veto("liquidity deterioration")
        if it.symbol in positions and abs(positions[it.symbol]) > 0: return veto("position already open")
        if len([p for p in positions.values() if abs(p) > 0]) >= self.cfg.max_open_positions: return veto("max open positions")
        qty = min(it.qty, self.max_qty(equity, it.entry, it.stop, ctx.get("sigma_ratio", 1.0)))
        if qty <= 0: return veto("zero size")
        gross = sum(abs(v) for v in positions.values()) + pending_notional
        room = equity * self.cfg.max_gross_exposure - gross
        lev_room = equity * self.cfg.max_leverage - gross
        sym_room = equity * self.cfg.max_symbol_concentration * self.cfg.max_gross_exposure - abs(positions.get(it.symbol, 0.0))
        sgn = 1.0 if it.side == "BUY" else -1.0; corr_room = float("inf")
        for g in CORR_GROUPS:
            if it.symbol in g:
                net_same = sum(v for s, v in positions.items() if s in g and v * sgn > 0 and s != it.symbol)
                corr_room = equity * self.cfg.max_corr_group_exposure - abs(net_same)
        limit = max(0.0, min(room, lev_room, sym_room, corr_room))
        qty = min(qty, limit / it.entry)
        if qty * it.entry < 5.0: return veto("exposure limits leave no room (min notional)")
        self._log(ts, "approve", symbol=it.symbol, side=it.side, qty=qty, entry=it.entry, stop=it.stop)
        return True, "APPROVED", qty

    # ---------------- control ----------------
    def pause(self, ts, by, reason="manual"):
        if self.state == ACTIVE: self.state = PAUSED; self.reason = f"manual pause by {by}: {reason}"; self._log(ts, "PAUSE", by=by, reason=reason)

    def resume(self, ts, by, force=False):
        """Recovery procedure: PAUSED may resume if its trigger is cleared; HALTED requires force=True and is logged."""
        if self.state == ACTIVE: return True, "already active"
        if self.state == HALTED and not force: return False, f"HALTED ({self.reason}); explicit acknowledgement required"
        if self.state == PAUSED and self.reason.startswith("daily loss") and not force: return False, "daily-loss pause lasts until next UTC day unless forced"
        self._log(ts, "resume", by=by, force=force, was=self.state, reason=self.reason); self.state = ACTIVE; self.reason = ""; self.paused_until = None
        return True, "resumed"

    def rebaseline(self, ts, by, equity):
        """Explicit, audited reset of the drawdown peak (after a HALT review)."""
        self._log(ts, "rebaseline", by=by, old_peak=self.peak, equity=equity); self.peak = equity

    def snapshot(self):
        eq = self.last_equity
        return {"state": self.state, "reason": self.reason, "peak": self.peak, "drawdown": (self.peak - eq) / self.peak if self.peak else 0.0,
                "daily_pnl": eq - self.day_start, "daily_pnl_pct": (eq - self.day_start) / self.day_start if self.day_start else 0.0,
                "vetoes": self.vetoes, "audit_records": self.audit.n}
