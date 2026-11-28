"""SURVIVOR: independent risk veto. Nothing may place an order without it.

Halt semantics (Stage 2 fix — the v0 backtest never simulated a new day,
so a daily-loss halt latched at tick 127 stayed latched for the whole 40k-tick
run and the model placed 5 trades total):
- "max drawdown" is LATCHED: only a manual reset clears it (Stage 6 procedure).
- "daily loss" resets at the next day boundary: ``new_day`` clears it and
  re-anchors ``day_start``. A daily limit that never resets is a run-long
  death sentence, not a daily limit.
"""
class Survivor:
    def __init__(self, cfg):
        self.c, self.halted, self.day_start = cfg, False, cfg.initial_capital
        self.reason = ""
    def new_day(self, equity):
        self.day_start = equity
        if self.reason == "daily loss":
            # Daily-loss halt ends at the day boundary; max-drawdown stays latched.
            self.halted, self.reason = False, ""
    def check(self, equity, peak):
        # Max drawdown dominates and is sticky: once it trips, the reason
        # must never be downgraded to "daily loss" (which new_day clears).
        # (v0 overwrote the reason in the second branch, so a combined halt
        # could be cleared at the day boundary — found by the Stage 2 test.)
        if equity < peak * (1 - self.c.max_drawdown):
            self.halted, self.reason = True, "max drawdown"   # latched
        elif not self.halted and equity < self.day_start * (1 - self.c.daily_loss_limit):
            self.halted, self.reason = True, "daily loss"
        return not self.halted
    def size(self, equity, peak, price, stop_dist, has_position):
        """Returns approved qty (0 = veto)."""
        if has_position or stop_dist <= 0 or not self.check(equity, peak): return 0.0
        q_risk = equity * self.c.max_risk_per_trade / stop_dist
        q_lev = equity * self.c.max_leverage / price
        return max(0.0, min(q_risk, q_lev))
