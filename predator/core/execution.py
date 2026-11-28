from dataclasses import dataclass
from typing import Optional

def walk_book(levels, qty):
    rem, cost = qty, 0.0
    for p, s in levels:
        t = min(rem, s); cost += t * p; rem -= t
        if rem <= 1e-12: break
    filled = qty - rem
    return filled, (cost / filled if filled > 0 else 0.0)

@dataclass
class Position:
    side: int; qty: float; entry: float; stop: float; target: float; open_ts: int

class PaperAccount:
    """Market-order paper account. Fills walk the book of the tick on which the
    order is EXECUTED (after latency), never the signal tick."""
    def __init__(self, capital, fee):
        self.cash = self.equity = self.peak = capital
        self.start, self.fee = capital, fee
        self.pos: Optional[Position] = None
        self.ledger = []; self.fees_paid = 0.0

    def open(self, side, qty, tick, stop, target):
        levels = tick.asks if side > 0 else tick.bids
        filled, px = walk_book(levels, qty)
        if filled <= 0: return False
        fee = filled * px * self.fee
        self.cash -= fee; self.fees_paid += fee
        self.pos = Position(side, filled, px, stop, target, tick.ts)
        return True

    def open_filled(self, side, qty, price, fee_rate, ts, stop, target):
        """Open a position at an ENGINE-computed fill (Stage 7): ``qty``
        is the FILLED qty and ``price`` the fill avg price (limit/maker
        and TWAP fills do not walk the book here — the engine already
        did). Returns False on a zero fill."""
        if qty <= 0 or price <= 0: return False
        fee = qty * price * fee_rate
        self.cash -= fee; self.fees_paid += fee
        self.pos = Position(side, qty, price, stop, target, ts)
        return True

    def add_to_position(self, qty, price, fee_rate):
        """Add a later fill of the same parent order (TWAP child, limit
        remainder) to the open position: weighted-average entry. Stop /
        target stay as set by the FIRST fill (documented, AUDIT.md §13)."""
        if self.pos is None or qty <= 0 or price <= 0: return False
        fee = qty * price * fee_rate
        self.cash -= fee; self.fees_paid += fee
        p = self.pos
        p.entry = (p.qty * p.entry + qty * price) / (p.qty + qty)
        p.qty += qty
        return True

    def close(self, tick, reason):
        p = self.pos
        levels = tick.bids if p.side > 0 else tick.asks
        filled, px = walk_book(levels, p.qty)
        if filled < p.qty:                      # partial: remainder at worst level (conservative)
            worst = levels[-1][0]
            px = (filled * px + (p.qty - filled) * worst) / p.qty
        gross = p.side * (px - p.entry) * p.qty
        fee = p.qty * px * self.fee
        self.cash += gross - fee; self.fees_paid += fee
        # ledger pnl includes both-leg fees
        entry_fee = p.qty * p.entry * self.fee
        self.ledger.append(dict(open_ts=p.open_ts, close_ts=tick.ts, side=p.side, qty=p.qty,
                                entry=p.entry, exit=px, pnl=gross - fee - entry_fee, reason=reason))
        self.pos = None

    def mark(self, tick):
        u = 0.0
        if self.pos:
            u = self.pos.side * (tick.mid - self.pos.entry) * self.pos.qty
        self.equity = self.cash + u
        self.peak = max(self.peak, self.equity)
        return self.equity
