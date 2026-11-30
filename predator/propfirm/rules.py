"""Firm-independent prop-firm rule engine.

No firm's real rules are shipped as facts: `presets/` contains generic TEMPLATES only. Rules change and many firms restrict or
forbid automated/bot trading; you must verify the current official rules and eligibility yourself before using any firm.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict


@dataclass
class RuleSet:
    name: str = "generic-template"
    account_size: float = 1000.0
    profit_target_pct: float | None = 8.0
    daily_drawdown_pct: float | None = 5.0
    daily_drawdown_basis: str = "start_of_day_equity"      # start_of_day_equity | start_of_day_balance
    overall_drawdown_pct: float | None = 10.0
    drawdown_type: str = "static"                          # static (from initial) | trailing (from peak equity)
    trailing_lock_at_initial: bool = False                 # trailing stops trailing once peak reaches initial + buffer
    max_leverage: float | None = 5.0
    max_open_positions: int | None = None
    min_trading_days: int = 0
    min_trade_minutes: float = 0.0                         # minimum holding time (some firms ban sub-minute scalping)
    consistency_max_day_share_pct: float | None = None     # best day profit must be <= x% of total profit
    news_blackouts: list = field(default_factory=list)     # [(start_ts, end_ts, label)]
    weekend_flat: bool = False
    allow_automation: bool | None = None                   # None = UNKNOWN: verify with the firm
    payout_min_profit_pct: float | None = None
    payout_min_days: int = 0
    notes: str = "TEMPLATE. Verify current official rules (including whether automated trading is allowed) before use."

    @staticmethod
    def load(path):
        with open(path) as f: return RuleSet(**json.load(f))

    def to_json(self): return json.dumps(asdict(self), indent=2)


class PropFirmMonitor:
    """Evaluates equity/trade history against a RuleSet; also usable live as a Survivor guard (`guard`)."""
    def __init__(self, rules: RuleSet):
        self.r = rules; self.initial = rules.account_size; self.peak = rules.account_size; self.day = None; self.day_start_eq = rules.account_size
        self.day_start_bal = rules.account_size; self.days = {}; self.violations = []; self.balance = rules.account_size

    def _dd_floor(self):
        r = self.r
        if r.overall_drawdown_pct is None: return None
        if r.drawdown_type == "trailing":
            base = self.peak
            if r.trailing_lock_at_initial and self.peak >= self.initial * (1 + r.overall_drawdown_pct / 100): base = self.initial
            return base * (1 - r.overall_drawdown_pct / 100)
        return self.initial * (1 - r.overall_drawdown_pct / 100)

    def on_equity(self, ts, equity, balance=None):
        d = int(ts // 86400)
        if self.day != d:
            if self.day is not None and self.day in self.days: pass
            self.day = d; self.day_start_eq = equity; self.day_start_bal = balance if balance is not None else equity
        self.peak = max(self.peak, equity); self.balance = balance if balance is not None else self.balance
        v = []
        floor = self._dd_floor()
        if floor is not None and equity <= floor: v.append(f"overall drawdown breached (equity {equity:.2f} <= {floor:.2f})")
        if self.r.daily_drawdown_pct is not None:
            base = self.day_start_eq if self.r.daily_drawdown_basis == "start_of_day_equity" else self.day_start_bal
            if equity <= base * (1 - self.r.daily_drawdown_pct / 100): v.append(f"daily drawdown breached (equity {equity:.2f} <= {base * (1 - self.r.daily_drawdown_pct / 100):.2f})")
        for a, b, lab in self.r.news_blackouts:
            pass
        for x in v:
            if x not in self.violations: self.violations.append(x)
        return v

    def guard(self, ts, equity):
        """Survivor hook: returns a violation string to HALT, or None. Halts BEFORE a breach: uses 90% of each limit."""
        r = self.r; floor = self._dd_floor()
        if floor is not None:
            soft = self.initial - (self.initial - floor) * 0.9 if r.drawdown_type == "static" else self.peak - (self.peak - floor) * 0.9
            if equity <= soft: return f"approaching overall drawdown limit (soft stop at 90%)"
        d = int(ts // 86400)
        if self.day != d: self.day = d; self.day_start_eq = equity
        if r.daily_drawdown_pct is not None and equity <= self.day_start_eq * (1 - 0.9 * r.daily_drawdown_pct / 100): return "approaching daily drawdown limit (soft stop at 90%)"
        return None

    def in_blackout(self, ts):
        return any(a <= ts <= b for a, b, _ in self.r.news_blackouts)

    def evaluate(self, equity_curve, trades):
        """Full-history check -> dict(status, violations, progress)."""
        r = self.r; self.__init__(r); viol = []
        for ts, eq in equity_curve: viol += self.on_equity(ts, eq)
        days = {}
        for t in trades: days.setdefault(int(t["closed_ts"] // 86400), 0.0); days[int(t["closed_ts"] // 86400)] += t["net"]
        total = sum(t["net"] for t in trades); final = equity_curve[-1][1] if equity_curve else r.account_size
        pnl_pct = (final / r.account_size - 1) * 100
        if r.min_trade_minutes > 0:
            short = [t for t in trades if (t["closed_ts"] - t["opened_ts"]) / 60.0 < r.min_trade_minutes]
            if short: viol.append(f"{len(short)} trades shorter than min holding time {r.min_trade_minutes} min")
        if r.consistency_max_day_share_pct is not None and total > 0 and days:
            best = max(days.values())
            if best / total * 100 > r.consistency_max_day_share_pct: viol.append(f"consistency rule: best day = {best / total * 100:.1f}% of total profit")
        if r.weekend_flat:
            import datetime
            wk = [t for t in trades if datetime.datetime.utcfromtimestamp(t["closed_ts"]).weekday() >= 5]
            if wk: viol.append(f"{len(wk)} trades closed on weekends")
        if r.news_blackouts:
            nb = [t for t in trades if self.in_blackout(t["opened_ts"]) or self.in_blackout(t["closed_ts"])]
            if nb: viol.append(f"{len(nb)} trades inside news blackout windows")
        trading_days = len(days)
        target_ok = r.profit_target_pct is None or pnl_pct >= r.profit_target_pct
        days_ok = trading_days >= r.min_trading_days
        status = "FAILED" if viol else ("PASSED" if (target_ok and days_ok) else "IN_PROGRESS")
        payout = None
        if r.payout_min_profit_pct is not None: payout = {"eligible": pnl_pct >= r.payout_min_profit_pct and trading_days >= r.payout_min_days, "pnl_pct": pnl_pct, "trading_days": trading_days}
        return {"rules": r.name, "status": status, "violations": viol, "pnl_pct": pnl_pct, "profit_target_pct": r.profit_target_pct, "trading_days": trading_days,
                "min_trading_days": r.min_trading_days, "automation_permitted": r.allow_automation, "payout": payout,
                "warning": "Automation permission is UNKNOWN unless allow_automation is set from verified official rules." if r.allow_automation is None else None}
