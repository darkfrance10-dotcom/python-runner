"""SURVIVOR: independent risk veto. Nothing may place an order without it."""
class Survivor:
    def __init__(self, cfg):
        self.c, self.halted, self.day_start = cfg, False, cfg.initial_capital
        self.reason = ""
    def new_day(self, equity): self.day_start = equity
    def check(self, equity, peak):
        if equity < peak * (1 - self.c.max_drawdown):
            self.halted, self.reason = True, "max drawdown"   # latched
        if equity < self.day_start * (1 - self.c.daily_loss_limit):
            self.halted, self.reason = True, "daily loss"
        return not self.halted
    def size(self, equity, peak, price, stop_dist, has_position):
        """Returns approved qty (0 = veto)."""
        if has_position or stop_dist <= 0 or not self.check(equity, peak): return 0.0
        q_risk = equity * self.c.max_risk_per_trade / stop_dist
        q_lev = equity * self.c.max_leverage / price
        return max(0.0, min(q_risk, q_lev))
