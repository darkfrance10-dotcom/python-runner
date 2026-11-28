"""Risk veto layer. Telegram and signals both go through here; sells (risk reduction) are always allowed."""
from dataclasses import dataclass


@dataclass
class RiskLimits:
    max_position_pct: float = 0.25
    max_exposure_pct: float = 0.50
    max_daily_loss_pct: float = 0.03
    max_drawdown_pct: float = 0.10
    max_consecutive_losses: int = 4


class RiskManager:
    def __init__(self, limits: RiskLimits = None):
        self.l = limits or RiskLimits()
        self.paused = False
        self.halted_reason = None

    def evaluate(self, pf, marks):
        eq = pf.equity(marks)
        if self.halted_reason is None:
            if pf.max_dd >= self.l.max_drawdown_pct:
                self.halted_reason = f"max drawdown {pf.max_dd:.1%} reached"
            elif (pf.day_start_equity - eq) / pf.day_start_equity >= self.l.max_daily_loss_pct:
                self.halted_reason = "max daily loss reached"
            elif self._streak(pf) >= self.l.max_consecutive_losses:
                self.halted_reason = f"{self.l.max_consecutive_losses} consecutive losses"
        return eq

    @staticmethod
    def _streak(pf):
        n = 0
        for p in reversed(pf.closed_pnls):
            if p > 0:
                break
            n += 1
        return n

    def check_order(self, pf, side, symbol, qty, price, marks):
        if side == "sell":
            return True, "risk-reducing order"
        eq = self.evaluate(pf, marks)
        if self.paused:
            return False, "trading paused"
        if self.halted_reason:
            return False, f"halted: {self.halted_reason}"
        notional = qty * price
        cur = pf.pos.get(symbol, [0, 0])[0] * marks.get(symbol, price)
        if cur + notional > self.l.max_position_pct * eq:
            return False, "position size limit"
        if pf.exposure(marks) + notional > self.l.max_exposure_pct * eq:
            return False, "total exposure limit"
        return True, "ok"

    def resume(self, pf, marks):
        self.evaluate(pf, marks)
        if self.halted_reason:
            return False, f"cannot resume: {self.halted_reason} (manual reset required)"
        self.paused = False
        return True, "resumed"
