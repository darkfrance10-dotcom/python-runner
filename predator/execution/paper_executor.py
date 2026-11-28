"""Simulated execution. No network code lives here, by design.

Causality: an order submitted at t becomes active at t+latency and can only be filled against
books with ts >= activation. Fills walk real (snapshot) depth, capped by a participation rate.
Limit orders rest and fill only if the book trades strictly through the limit (conservative).
"""
import uuid
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from engine.portfolio import Fill


@dataclass
class Book:
    symbol: str
    ts: float
    bids: List[Tuple[float, float]]   # best first
    asks: List[Tuple[float, float]]   # best first

    @property
    def mid(self):
        return (self.bids[0][0] + self.asks[0][0]) / 2


@dataclass
class Order:
    client_id: str
    symbol: str
    side: str
    qty: float
    type: str = "market"           # market | limit
    limit_px: Optional[float] = None
    submit_ts: float = 0.0
    expire_ts: Optional[float] = None
    filled: float = 0.0
    status: str = "pending"        # pending | partial | filled | canceled | expired
    activate_ts: float = 0.0
    nfills: int = field(default=0)
    rested: bool = False           # True once seen resting (not marketable) after activation

    @property
    def remaining(self):
        return self.qty - self.filled


class PaperExecutor:
    def __init__(self, taker_fee=0.001, maker_fee=0.001, latency_s=0.25,
                 extra_slip_bps=1.0, participation=0.2, default_ttl_s=30.0):
        self.taker_fee, self.maker_fee = taker_fee, maker_fee
        self.latency_s, self.extra_slip = latency_s, extra_slip_bps / 1e4
        self.participation, self.ttl = participation, default_ttl_s
        self.orders = {}

    def submit(self, o: Order, now: float) -> Order:
        if o.client_id in self.orders:        # idempotency: same client id never creates a 2nd order
            return self.orders[o.client_id]
        if o.qty <= 0 or o.side not in ("buy", "sell"):
            raise ValueError("invalid order")
        if o.type == "limit" and not o.limit_px:
            raise ValueError("limit order needs limit_px")
        o.submit_ts, o.activate_ts = now, now + self.latency_s
        o.expire_ts = o.expire_ts or now + self.ttl
        self.orders[o.client_id] = o
        return o

    def cancel(self, client_id):
        o = self.orders.get(client_id)
        if o and o.status in ("pending", "partial"):
            o.status = "canceled"

    def open_orders(self, symbol=None):
        return [o for o in self.orders.values() if o.status in ("pending", "partial") and (symbol in (None, o.symbol))]

    def on_book(self, book: Book) -> List[Fill]:
        fills = []
        for o in self.open_orders(book.symbol):
            if book.ts < o.activate_ts:
                continue                       # not live yet: cannot use this book
            if o.expire_ts is not None and book.ts > o.expire_ts:
                o.status = "expired"
                continue
            f = self._try_fill(o, book)
            if f:
                fills.append(f)
        return fills

    def _try_fill(self, o: Order, b: Book) -> Optional[Fill]:
        levels = b.asks if o.side == "buy" else b.bids
        if o.type == "limit":
            ok = (lambda px: px <= o.limit_px) if o.side == "buy" else (lambda px: px >= o.limit_px)
            marketable = [(p, q) for p, q in levels if ok(p)]
            if marketable and not o.rested:
                return self._walk(o, b, marketable, "taker")   # crossed the book on arrival: pay taker
            if not marketable:
                o.rested = True                                # joined the book as a resting order
                return None
            # Was resting; only fill (as maker, at our limit) if the market trades STRICTLY through it.
            through = [(p, q) for p, q in marketable if (p < o.limit_px if o.side == "buy" else p > o.limit_px)]
            if not through:
                return None
            q = min(o.remaining, self.participation * sum(x for _, x in through))
            return self._record(o, b, q, o.limit_px, "maker", b.mid)
        return self._walk(o, b, levels, "taker")

    def _walk(self, o, b, levels, liq):
        cap = min(o.remaining, self.participation * sum(q for _, q in levels))
        got, cost = 0.0, 0.0
        for p, q in levels:
            take = min(q, cap - got)
            if take <= 0:
                break
            got += take
            cost += take * p
        if got <= 0:
            return None
        px = cost / got
        px *= (1 + self.extra_slip) if o.side == "buy" else (1 - self.extra_slip)
        return self._record(o, b, got, px, liq, b.mid)

    def _record(self, o, b, qty, px, liq, ref_mid):
        fee = qty * px * (self.taker_fee if liq == "taker" else self.maker_fee)
        slip = (px - ref_mid) * qty if o.side == "buy" else (ref_mid - px) * qty
        o.filled += qty
        o.nfills += 1
        o.status = "filled" if o.remaining < 1e-12 else "partial"
        return Fill(f"{o.client_id}-{o.nfills}", o.client_id, o.symbol, o.side, qty, px, fee,
                    max(slip, 0.0) if liq == "taker" else 0.0, liq, b.ts)


def new_client_id() -> str:
    return uuid.uuid4().hex[:16]
