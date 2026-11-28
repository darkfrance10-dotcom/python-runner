def kelly_fraction(p_win, b):
    """Full-Kelly fraction for win prob p and payoff ratio b (win b per 1 risked). Never negative."""
    if b <= 0:
        return 0.0
    return max(0.0, (p_win * b - (1 - p_win)) / b)


def size_notional(equity, cash, p_win, tp_bps, stop_bps, max_position_pct=0.25, kelly_mult=0.25, risk_pct=0.005):
    """Min of: fractional Kelly, volatility-targeted risk budget, hard position cap, available cash.
    Returns (notional, breakdown). Size never grows with a winning streak: it depends only on equity and current edge."""
    b = tp_bps / stop_bps
    kel = kelly_mult * kelly_fraction(p_win, b) * equity
    risk_budget = risk_pct * equity / (stop_bps / 1e4)
    cap = max_position_pct * equity
    n = max(0.0, min(kel, risk_budget, cap, cash * 0.98))
    return n, {"kelly": kel, "risk_budget": risk_budget, "cap": cap, "cash": cash * 0.98}
