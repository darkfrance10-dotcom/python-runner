"""Stage 6 — Position sizing (Part 8), pure and unit-testable.

FORMULA (all notionals in the account currency; ``stop_dist`` is the
stop distance in PRICE units, e.g. 25 bps of a $100 price = $0.25):

    risk_amount   = equity x risk_per_trade
    qty_risk      = risk_amount / stop_dist          (the risk-sized qty)
    qty_leverage  = equity x max_leverage / price    (the leverage cap)
    qty           = min(qty_risk, qty_leverage)
    qty           = min(qty, symbol_budget / price)  (per-symbol exposure)
    qty           = min(qty, total_budget / price)   (total exposure)
    qty           = min(qty, corr_budget / price)    (correlation-adjusted)

where the budgets are, in notional terms:

    symbol_budget = max_symbol_exposure x equity - existing notional
                    in the SAME symbol (0 if already positioned: one
                    position per symbol, the core discipline)
    total_budget  = max_total_exposure x equity - total existing notional
    corr_budget   = max_correlated_exposure x equity
                    - sum over existing positions of max(0, rho) x notional
                    (``correlation.correlated_exposure`` of the existing
                    book against the new symbol)

Every cap that binds is named in ``caps_applied`` (in the order the caps
were applied), so a sized-down order can be explained later: "risk size
20.0 -> leverage 30 -> symbol cap 6.0". A qty that reaches 0 (or below)
after the caps is BLOCKED, not rounded up: ``blocked=True`` with the
reason (e.g. "already positioned", "total exposure cap reached").

``size_position`` is pure: same inputs -> same output, no I/O, no
hidden state. The SURVIVOR agent calls it through
``Survivor.check_order``; ARBITER calls it for its intended size.
"""
from __future__ import annotations

from .correlation import CorrelationMatrix, correlated_exposure


def stop_distance(price: float, sl_bps: float) -> float:
    """Stop distance in price units from a stop in basis points."""
    return abs(float(price)) * float(sl_bps) / 1e4


def size_position(equity: float, price: float, stop_dist: float, *,
                  risk_per_trade: float, max_leverage: float,
                  max_symbol_exposure: float, max_total_exposure: float,
                  max_correlated_exposure: float,
                  symbol: str, positions: dict[str, float] | None = None,
                  correlations: CorrelationMatrix | None = None) -> dict:
    """Size one trade. ``positions`` maps symbol -> existing notional
    (absolute value). Returns a dict with ``qty``, ``notional``,
    ``caps_applied`` (ordered), ``reasons``, ``blocked`` and the
    intermediate quantities (``qty_risk``, ``qty_leverage``) for audit.
    """
    positions = dict(positions or {})
    corr = correlations or CorrelationMatrix.default()
    out: dict = {"qty": 0.0, "notional": 0.0, "qty_risk": 0.0,
                 "qty_leverage": 0.0, "caps_applied": [], "reasons": [],
                 "blocked": False, "risk_amount": 0.0}
    if equity <= 0 or price <= 0:
        out["blocked"] = True
        out["reasons"].append(
            f"cannot size: equity={equity}, price={price} (need both > 0)")
        return out
    if stop_dist <= 0:
        out["blocked"] = True
        out["reasons"].append("cannot size: stop distance <= 0")
        return out
    if symbol in positions and abs(positions[symbol]) > 0:
        out["blocked"] = True
        out["reasons"].append(
            f"already positioned in {symbol} "
            f"(notional {abs(positions[symbol]):.2f}): one position per symbol")
        return out

    risk_amount = equity * risk_per_trade
    qty_risk = risk_amount / stop_dist
    qty_lev = equity * max_leverage / price
    out["risk_amount"] = round(risk_amount, 4)
    out["qty_risk"] = round(qty_risk, 6)
    out["qty_leverage"] = round(qty_lev, 6)
    qty = min(qty_risk, qty_lev)
    if qty_lev < qty_risk:
        out["caps_applied"].append(
            f"leverage cap {max_leverage}x: {qty_risk:.4f} -> {qty_lev:.4f}")

    # Per-symbol exposure cap.
    symbol_budget = max_symbol_exposure * equity
    qty_sym = symbol_budget / price
    if qty_sym < qty:
        out["caps_applied"].append(
            f"per-symbol exposure cap {max_symbol_exposure:.0%}: "
            f"{qty:.4f} -> {qty_sym:.4f}")
        qty = qty_sym

    # Total exposure cap (remaining budget after existing positions).
    total_existing = sum(abs(v) for v in positions.values())
    total_budget = max_total_exposure * equity - total_existing
    qty_tot = total_budget / price
    if qty_tot < qty:
        out["caps_applied"].append(
            f"total exposure cap {max_total_exposure:.0%} "
            f"(existing notional {total_existing:.2f}): "
            f"{qty:.4f} -> {max(qty_tot, 0.0):.4f}")
        qty = qty_tot

    # Correlation-adjusted exposure cap. The new position's charged
    # exposure is its notional plus the rho-weighted existing book, so
    # the remaining budget for THIS symbol is the cap minus the
    # existing correlated load (the new position's own rho = 1).
    existing_corr = correlated_exposure(symbol, 0.0, positions, corr)
    corr_budget = max_correlated_exposure * equity - existing_corr
    qty_corr = corr_budget / price
    if qty_corr < qty:
        out["caps_applied"].append(
            f"correlation-adjusted exposure cap {max_correlated_exposure:.0%} "
            f"(existing correlated load {existing_corr:.2f}, "
            f"source: {corr.source}): {qty:.4f} -> {max(qty_corr, 0.0):.4f}")
        qty = qty_corr

    qty = max(0.0, qty)
    if qty <= 0:
        out["blocked"] = True
        out["reasons"].append(
            "exposure cap reached: no remaining budget for this symbol "
            f"(total existing {total_existing:.2f}, correlated load "
            f"{existing_corr:.2f})")
        return out
    out["qty"] = round(qty, 6)
    out["notional"] = round(qty * price, 2)
    out["reasons"].append(
        f"sized {out['qty']} @ {price} (notional {out['notional']:.2f}, "
        f"risk {risk_amount:.2f})")
    return out
