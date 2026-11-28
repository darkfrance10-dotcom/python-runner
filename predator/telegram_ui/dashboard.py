"""Pure rendering from live components. Anything not wired yet says so instead of inventing data."""
def _f(x, p=2, pre=""):
    return "n/a" if x is None else f"{pre}{x:,.{p}f}"


def render_dashboard(pf, risk, marks, mode="PAPER", regime=None, intelligence=None):
    eq = pf.equity(marks)
    s = pf.stats()
    status = "HALTED" if risk.halted_reason else ("PAUSED" if risk.paused else "ACTIVE")
    return (
        "PROJECT PREDATOR\n"
        f"MODE: {mode} TRADING (all figures SIMULATED)\n"
        f"TRADING: {status}" + (f" - {risk.halted_reason}" if risk.halted_reason else "") + "\n\n"
        f"Initial Capital: ${pf.initial:,.2f}\n"
        f"Equity: ${eq:,.2f}\nAvailable Cash: ${pf.cash:,.2f}\n"
        f"Total P&L: ${eq - pf.initial:,.2f}\n"
        f"Today's P&L: ${eq - pf.day_start_equity:,.2f}\n\n"
        f"Open Positions: {len(pf.pos)}\nClosed Trades: {s['trades']}\n"
        f"Win Rate: {'n/a' if s['win_rate'] is None else format(s['win_rate'], '.0%')}\n"
        f"Profit Factor: {_f(s['profit_factor'])}\n"
        f"Max Drawdown: {pf.max_dd:.2%}\n"
        f"Fees paid: ${s['fees']:,.2f} | Slippage: ${s['slippage']:,.2f}\n\n"
        f"Market Regime: {regime or 'N/A (regime module not connected yet)'}\n"
        f"Intelligence Engine: {intelligence or 'NOT CONNECTED'}\n"
        f"Risk Engine: ACTIVE"
    )


def render_positions(pf, marks):
    if not pf.pos:
        return "No open SIMULATED positions."
    lines = ["SIMULATED positions:"]
    for s, (q, b) in pf.pos.items():
        m = marks.get(s, b)
        lines.append(f"{s}: qty {q:.6f} @ cost {b:,.2f} | mark {m:,.2f} | uPnL ${q*(m-b):,.2f}")
    return "\n".join(lines)


def render_history(pf, n=10):
    if not pf.fills:
        return "No SIMULATED fills yet."
    return "Last SIMULATED fills:\n" + "\n".join(
        f"{f.side.upper()} {f.symbol} {f.qty:.6f} @ {f.price:,.2f} fee ${f.fee:.3f} ({f.liquidity})" for f in pf.fills[-n:])


def render_risk(pf, risk, marks):
    eq = pf.equity(marks)
    l = risk.l
    return (f"Risk (SIMULATED account)\nDrawdown: {pf.max_dd:.2%} / limit {l.max_drawdown_pct:.0%}\n"
            f"Daily P&L: ${eq - pf.day_start_equity:,.2f} / limit {l.max_daily_loss_pct:.0%}\n"
            f"Exposure: ${pf.exposure(marks):,.2f} / {l.max_exposure_pct:.0%} of equity\n"
            f"Consecutive losses: {risk._streak(pf)} / {l.max_consecutive_losses}\n"
            f"State: {'HALTED: ' + risk.halted_reason if risk.halted_reason else ('PAUSED' if risk.paused else 'OK')}")
