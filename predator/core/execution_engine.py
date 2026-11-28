"""Stage 7 — advanced paper execution engine (Part 9). Pure: no I/O, no bus,
no network, no wall clock. Every fill is computed from ONE book — the book
of the tick on which the order ARRIVES (decision tick + latency) or a later
tick for resting / TWAP orders. A fill NEVER uses the decision tick's book
unless latency is zero (it is not: ``Config.latency_ticks`` defaults to 1),
and NEVER uses a future book. The agent owns the tick loop; this module
owns the fill math.

Execution model spec (parameters live in ``core/config.py`` unless noted):

- Order types: MARKET and LIMIT. A market order walks the contra side of
  the arrival book. A limit order that is already marketable on arrival
  (best ask <= limit for a buy, best bid >= limit for a sell) crosses the
  book on arrival and pays TAKER fees — the v1 semantics
  (``execution/paper_executor.py`` ``_try_fill``). A limit that is NOT
  marketable on arrival RESTS (maker) and fills afterwards ONLY when the
  market trades STRICTLY through its limit price (best ask < limit for a
  buy, best bid > limit for a sell). A resting limit sitting AT the touch
  price (ask == limit) does NOT fill — touch is not a trade-through.
- Aggressive (taker) vs passive (maker): taker fills pay ``taker_fee``,
  resting-limit fills pay ``maker_fee`` and execute AT the limit price.
  Slippage is measured against the mid of the book AT EXECUTION TIME
  (signed: positive = cost, negative = price improvement vs mid) and is
  reported split into the walk component (``walk_slippage_bps``) and the
  market-impact component (``impact_bps``).
- Liquidity constraint: a fill can never exceed the depth the book offers
  at the relevant levels, further capped by ``max_participation`` (fraction
  of the side's offered depth one fill may take; default 1.0 = no cap
  beyond the book for an immediate order). A market order that exhausts
  the book leaves the remainder unfilled — PARTIALLY_FILLED, remainder
  cancelled, never invented.
- Queue priority (APPROXIMATION — stated honestly): true per-order queue
  position is unmeasurable from public L2 data (Stage 5 established the
  same for cancels: no public OKX/Bybit WS topic exposes per-order
  add/cancel events). The model is: when a limit order rests, the depth
  ahead of it at its price level is the total depth on our side at prices
  at-or-better than the limit (``queue_ahead``). On each later tick the
  opposing aggressive volume of that tick (``sell_vol`` for a buy limit,
  ``buy_vol`` for a sell limit — the volume that hit our side) consumes
  the queue ahead first; our order starts filling only after the queue
  ahead is exhausted AND the market has traded strictly through the
  limit. ``queue_ahead`` is reported on every fill so the approximation
  is auditable; it is NOT a measured queue position.
- Partial fills / time-in-force: GTC rests until filled (no expiry in
  this stage — a working order that never trades stays WORKING; expiry is
  a Stage 8 runtime concern). IOC: whatever fills on the arrival tick
  fills; the remainder is cancelled. FOK: the arrival tick must fill the
  FULL qty or nothing fills at all. A market order's remainder after the
  book is exhausted is cancelled (a market order cannot rest).
- Market impact (documented simple model, no invented precision):
  linear temporary impact proportional to the participation rate,
  ``impact_bps = impact_kappa_bps * participation`` with
  ``participation = filled_qty / total depth offered on the contra side``
  and ``impact_kappa_bps = 10.0`` by default (taking 100% of the side's
  offered depth moves the price 10 bps against you; taking 10% moves it
  1 bp). Impact is charged to SUBSEQUENT fills within the same parent
  order's execution window (the agent opens a window per parent order):
  the first fill of a window pays the walk price only; each later fill
  (TWAP child 2+, ...) pays the walk price shifted by the impact
  accumulated from the earlier fills of that window. Impact NEVER applies
  to a passive (maker) fill and resets when the parent order completes.
  The parameter is a modelling choice, not a measured market constant.
- Latency: an order decided at tick ``t`` arrives at ``t + latency_ticks``
  (``Config.latency_ticks`` = 1). The engine never sees the decision tick's
  book; the agent enforces the arrival gate.
- Funding (perps): ``FundingLedger.accrue`` charges open positions at
  each funding interval from the OKX funding rate WHEN SUPPLIED. A
  ``None`` rate records ``status: "unavailable"`` and charges 0 — a
  funding rate is NEVER invented. Payment (positive = we pay) is
  ``side * qty * price * rate`` (long pays a positive rate).
- TWAP splitter: ``split_twap`` divides an intended qty into N equal
  child qtys (last child takes the rounding remainder so the slices sum
  exactly). Each child is a market order on successive ticks, capped by
  ``twap_participation`` (default 0.10 = at most 10% of the side's
  offered depth per child); unfilled child qty rolls into the next
  child; the last child's remainder, if the cap still binds, is left
  unfilled (never chased beyond the cap).

Fill-record contract (the Stage 6 §12.7 bug is fixed here and in the
agent): every fill carries ``filled_qty`` (what actually filled) and
``requested_qty`` (what was asked for) as SEPARATE fields; ``qty`` is
always the FILLED qty. ``remaining_qty`` is what is still unfilled
after this event. ``status`` is the ORDER state after the event:
FILLED (remaining 0), PARTIALLY_FILLED (filled some, still working or
remainder cancelled — see ``note``), WORKING (filled 0, still working),
CANCELLED (terminated with remainder: IOC/FOK), REJECTED (terminated,
zero fill: no liquidity / invalid order).

PAPER ONLY — no live order-placement code exists anywhere in this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field

EPS = 1e-12

# --- orders / books ---------------------------------------------------------

@dataclass(frozen=True)
class Order:
    """A parent order as approved by SURVIVOR. ``qty`` is the REQUESTED
    qty; what fills is reported per fill, never assumed."""
    order_id: str
    symbol: str
    side: int                     # +1 buy, -1 sell
    qty: float                    # requested qty
    order_type: str = "market"    # market | limit
    limit_price: float | None = None
    tif: str = "GTC"              # GTC | IOC | FOK
    decision_ts: float = 0.0
    latency_ticks: int = 1
    twap_slices: int = 1          # 1 = immediate; >1 = TWAP child count
    max_participation: float = 1.0  # fraction of the side's offered depth

    def __post_init__(self):
        if self.side not in (1, -1):
            raise ValueError("Order.side must be +1 (buy) or -1 (sell)")
        if self.qty <= 0:
            raise ValueError("Order.qty must be > 0")
        if self.order_type not in ("market", "limit"):
            raise ValueError(f"unknown order_type {self.order_type!r}")
        if self.order_type == "limit" and self.limit_price is None:
            raise ValueError("limit order needs limit_price")
        if self.tif not in ("GTC", "IOC", "FOK"):
            raise ValueError(f"unknown tif {self.tif!r}")
        if self.twap_slices < 1:
            raise ValueError("twap_slices must be >= 1")
        if not 0.0 < self.max_participation <= 1.0:
            raise ValueError("max_participation must be in (0, 1]")

    @property
    def arrival_ts(self) -> float:
        """First tick on which this order may touch a book."""
        return self.decision_ts + self.latency_ticks


@dataclass(frozen=True)
class BookView:
    """One book snapshot: the ONLY market data a fill may use. ``buy_vol``
    / ``sell_vol`` are the aggressive volumes of this tick (they consume
    the queue ahead of a resting limit — see the module docstring)."""
    ts: float
    bids: tuple = ()              # best first: [(price, size), ...]
    asks: tuple = ()
    buy_vol: float = 0.0
    sell_vol: float = 0.0

    @property
    def mid(self) -> float:
        if not self.bids or not self.asks:
            return 0.0
        return 0.5 * (self.bids[0][0] + self.asks[0][0])

    def levels(self, side: int) -> tuple:
        return self.asks if side > 0 else self.bids

    def own_levels(self, side: int) -> tuple:
        return self.bids if side > 0 else self.asks

    def side_depth(self, side: int) -> float:
        return sum(q for _, q in self.levels(side))

    def opposing_vol(self, side: int) -> float:
        """Aggressive volume that hit OUR side this tick."""
        return self.sell_vol if side > 0 else self.buy_vol


@dataclass
class WorkingOrder:
    """Mutable execution state of one parent order, held by the agent."""
    order: Order
    filled: float = 0.0
    queue_ahead: float = 0.0      # depth ahead at our limit level (limits)
    rested: bool = False          # True once seen resting (not marketable)
    rested_reported: bool = False  # WORKING record already emitted
    twap_child: int = 0           # TWAP children already launched
    twap_rollover: float = 0.0    # unfilled child qty carried forward
    twap_slices: list = field(default_factory=list)  # planned child qtys
    status: str = "WORKING"
    done: bool = False

    @property
    def remaining(self) -> float:
        return max(0.0, self.order.qty - self.filled)


@dataclass
class Fill:
    """One fill event. ``qty`` is ALWAYS the filled qty (Stage 7 fix);
    ``requested_qty`` is what the parent order asked for."""
    order_id: str
    symbol: str
    side: int
    kind: str                     # open | close | order (state record)
    ts: float
    requested_qty: float
    filled_qty: float
    avg_price: float
    fee: float
    fee_rate: float
    liquidity: str                # taker | maker | none
    slippage_bps: float           # signed vs the execution book's mid
    walk_slippage_bps: float      # walk component (before impact)
    impact_bps: float             # impact shift applied to THIS fill
    participation: float          # filled / offered depth on the side
    remaining_qty: float
    status: str                   # FILLED | PARTIALLY_FILLED | WORKING |
    #                               CANCELLED | REJECTED
    queue_ahead: float = 0.0
    twap_child: int | None = None
    note: str = ""

    @property
    def qty(self) -> float:
        """Alias: ``qty`` is the filled qty, always."""
        return self.filled_qty

    def to_dict(self) -> dict:
        return {"order_id": self.order_id, "symbol": self.symbol,
                "side": self.side, "kind": self.kind, "ts": self.ts,
                "qty": self.filled_qty, "requested_qty": self.requested_qty,
                "filled_qty": self.filled_qty, "avg_price": self.avg_price,
                "price": self.avg_price, "fee": self.fee,
                "fee_rate": self.fee_rate, "liquidity": self.liquidity,
                "slippage_bps": round(self.slippage_bps, 4),
                "walk_slippage_bps": round(self.walk_slippage_bps, 4),
                "impact_bps": round(self.impact_bps, 4),
                "participation": round(self.participation, 4),
                "remaining_qty": self.remaining_qty, "status": self.status,
                "queue_ahead": round(self.queue_ahead, 4),
                "twap_child": self.twap_child, "note": self.note}


def split_twap(qty: float, n_slices: int) -> list[float]:
    """Equal TWAP slices; the last slice takes the rounding remainder so
    the slices sum to exactly ``qty``."""
    if n_slices < 1:
        raise ValueError("n_slices must be >= 1")
    if qty <= 0:
        raise ValueError("qty must be > 0")
    if n_slices == 1:
        return [qty]
    base = qty / n_slices
    slices = [base] * (n_slices - 1)
    slices.append(qty - sum(slices))
    return slices


# --- funding ----------------------------------------------------------------

class FundingLedger:
    """Funding payments on open perps positions. A rate of ``None`` means
    'no funding rate available' — it is recorded honestly and charges 0.
    A funding rate is NEVER invented here."""

    def __init__(self):
        self.payments: list[dict] = []
        self.total_paid: float = 0.0
        self.unavailable: int = 0

    def accrue(self, symbol: str, side: int, qty: float, price: float,
               rate: float | None, ts: float) -> dict:
        """Charge one funding interval. ``payment`` is positive when WE
        pay (long pays a positive rate). Returns the payment record."""
        symbol = symbol.upper()
        if rate is None:
            self.unavailable += 1
            rec = {"symbol": symbol, "ts": ts, "rate": None, "payment": 0.0,
                   "status": "unavailable",
                   "note": "funding rate unavailable — charged 0, never invented"}
            self.payments.append(rec)
            return rec
        payment = side * qty * price * float(rate)
        self.total_paid += payment
        rec = {"symbol": symbol, "ts": ts, "rate": float(rate),
               "payment": payment, "status": "accrued",
               "notional": qty * price,
               "note": f"funding {rate:.6f} on notional {qty * price:.2f}"}
        self.payments.append(rec)
        return rec


# --- engine -----------------------------------------------------------------

class ExecutionEngine:
    """Pure fill simulation for one parent order at a time (the agent
    serializes parent orders: one position at a time, as in Stage 4)."""

    def __init__(self, taker_fee: float = 0.0004, maker_fee: float = 0.0002,
                 impact_kappa_bps: float = 10.0,
                 twap_participation: float = 0.10):
        if taker_fee < 0 or maker_fee < 0:
            raise ValueError("fees must be >= 0")
        if impact_kappa_bps < 0:
            raise ValueError("impact_kappa_bps must be >= 0")
        if not 0.0 < twap_participation <= 1.0:
            raise ValueError("twap_participation must be in (0, 1]")
        self.taker_fee = taker_fee
        self.maker_fee = maker_fee
        self.impact_kappa_bps = impact_kappa_bps
        self.twap_participation = twap_participation
        # Accumulated temporary impact (bps) per symbol for the CURRENT
        # parent order's window. Reset by begin_window / end_window.
        self._impact: dict[str, float] = {}
        self.funding = FundingLedger()

    # ------------------------------------------------------------ windows
    def begin_window(self, symbol: str) -> None:
        self._impact[symbol.upper()] = 0.0

    def end_window(self, symbol: str) -> None:
        self._impact.pop(symbol.upper(), None)

    def window_impact_bps(self, symbol: str) -> float:
        return self._impact.get(symbol.upper(), 0.0)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _walk(levels: tuple, qty: float) -> tuple[float, float]:
        """Walk ``levels`` for ``qty``. Returns (filled, avg_price)."""
        rem, cost = qty, 0.0
        for p, s in levels:
            take = min(rem, s)
            cost += take * p
            rem -= take
            if rem <= EPS:
                break
        filled = qty - rem
        return filled, (cost / filled if filled > EPS else 0.0)

    def _slippage_bps(self, side: int, price: float, mid: float) -> float:
        """Signed cost in bps vs mid: positive = we paid for the fill."""
        if mid <= 0 or price <= 0:
            return 0.0
        return (price - mid) / mid * 1e4 if side > 0 else (mid - price) / mid * 1e4

    def _shift_for_impact(self, side: int, price: float,
                          impact_bps: float) -> float:
        """Shift a walk price against us by the accumulated impact."""
        if impact_bps <= 0:
            return price
        return price * (1 + impact_bps / 1e4) if side > 0 else price * (1 - impact_bps / 1e4)

    def _note_impact(self, symbol: str, participation: float) -> None:
        """A taker fill adds linear temporary impact to its window."""
        if participation > 0:
            sym = symbol.upper()
            self._impact[sym] = self._impact.get(sym, 0.0) + \
                self.impact_kappa_bps * participation

    def _base_fill(self, order: Order, book: BookView, filled: float,
                   avg_price: float, fee_rate: float, liquidity: str,
                   walk_avg: float, impact_bps: float, participation: float,
                   remaining: float, status: str, queue_ahead: float = 0.0,
                   twap_child: int | None = None, note: str = "",
                   kind: str = "open") -> Fill:
        mid = book.mid
        return Fill(order_id=order.order_id, symbol=order.symbol,
                    side=order.side, kind=kind, ts=book.ts,
                    requested_qty=order.qty, filled_qty=filled,
                    avg_price=avg_price, fee=filled * avg_price * fee_rate,
                    fee_rate=fee_rate, liquidity=liquidity,
                    slippage_bps=self._slippage_bps(order.side, avg_price, mid),
                    walk_slippage_bps=self._slippage_bps(order.side, walk_avg, mid),
                    impact_bps=impact_bps, participation=participation,
                    remaining_qty=remaining, status=status,
                    queue_ahead=queue_ahead, twap_child=twap_child, note=note)

    def empty_fill(self, order: Order, book: BookView, status: str,
                   note: str = "", queue_ahead: float = 0.0,
                   remaining: float | None = None) -> Fill:
        """A fill record for an event with zero fill (WORKING / CANCELLED /
        REJECTED): no price, no fee, no slippage — the order state is the
        information. ``kind`` is "order" (a state record, not a fill), so
        consumers filtering ``kind == "open"`` never count it as a fill."""
        return self._base_fill(order, book, 0.0, 0.0, 0.0, "none", 0.0,
                               0.0, 0.0,
                               order.qty if remaining is None else remaining,
                               status, queue_ahead=queue_ahead, note=note,
                               kind="order")

    # ------------------------------------------------------------ market
    def arrival_fillable_qty(self, order: Order, book: BookView) -> float:
        """How much of ``order`` could fill on THIS book (arrival tick).
        Used for the FOK gate. Never exceeds the book's offered depth."""
        if order.order_type == "market":
            levels = book.levels(order.side)
        else:
            limit = order.limit_price
            ok = (lambda p: p <= limit) if order.side > 0 else (lambda p: p >= limit)
            levels = tuple(l for l in book.levels(order.side) if ok(l[0]))
        offered = sum(q for _, q in levels)
        return min(order.qty, order.max_participation * offered)

    def execute_market(self, order: Order, book: BookView,
                       qty: float | None = None,
                       max_participation: float | None = None,
                       twap_child: int | None = None) -> Fill:
        """One market (taker) fill against THIS book only. ``qty`` defaults
        to the full requested qty (a TWAP child passes its child qty).
        The window's accumulated impact shifts this fill; the fill then
        adds its own impact to the window for subsequent fills."""
        if book.ts < order.arrival_ts:
            raise ValueError("execute_market called on a pre-arrival book "
                             "(no-lookahead / latency gate lives in the agent)")
        want = order.qty if qty is None else qty
        cap_part = order.max_participation if max_participation is None \
            else max_participation
        levels = book.levels(order.side)
        offered = sum(q for _, q in levels)
        capped = min(want, cap_part * offered)
        filled, walk_avg = self._walk(levels, capped)
        participation = (filled / offered) if offered > EPS else 0.0
        impact = self.window_impact_bps(order.symbol)
        exec_avg = self._shift_for_impact(order.side, walk_avg, impact) \
            if filled > EPS else 0.0
        if filled > EPS:
            self._note_impact(order.symbol, participation)
        remaining = max(0.0, want - filled)
        if filled <= EPS:
            status, note = "REJECTED", "no liquidity on the arrival book"
        elif remaining <= EPS:
            status, note = "FILLED", ""
        else:
            status = "PARTIALLY_FILLED"
            note = ("book exhausted — remainder cancelled, never invented; "
                    "TWAP remainder rolls to the next child" if twap_child is not None
                    else "book exhausted — remainder cancelled, never invented")
        return self._base_fill(order, book, filled, exec_avg, self.taker_fee,
                               "taker" if filled > EPS else "none",
                               walk_avg, impact, participation,
                               remaining, status, twap_child=twap_child,
                               note=note)

    # ------------------------------------------------------------ limit
    def evaluate_limit(self, working: WorkingOrder, book: BookView) -> Fill | None:
        """Evaluate one resting-or-arriving limit order against THIS book.
        Returns a Fill when something fills (or when the order terminates
        with zero fill: IOC/FOK cancel), else None (still working)."""
        order = working.order
        if book.ts < order.arrival_ts:
            raise ValueError("evaluate_limit called on a pre-arrival book")
        limit = order.limit_price
        side = order.side
        mid = book.mid
        if not working.rested:
            # Arrival tick: marketable (<= limit) crosses as taker (v1).
            ok = (lambda p: p <= limit) if side > 0 else (lambda p: p >= limit)
            marketable = tuple(l for l in book.levels(side) if ok(l[0]))
            if marketable:
                offered = sum(q for _, q in marketable)
                capped = min(working.remaining,
                             order.max_participation * offered)
                filled, walk_avg = self._walk(marketable, capped)
                participation = (filled / book.side_depth(side)) \
                    if book.side_depth(side) > EPS else 0.0
                impact = self.window_impact_bps(order.symbol)
                exec_avg = self._shift_for_impact(side, walk_avg, impact) \
                    if filled > EPS else 0.0
                if filled > EPS:
                    self._note_impact(order.symbol, participation)
                remaining = working.remaining - filled
                status = "FILLED" if remaining <= EPS else "PARTIALLY_FILLED"
                note = "" if remaining <= EPS else \
                    "crossed on arrival as taker; remainder rests (GTC) / cancelled (IOC/FOK)"
                return self._base_fill(order, book, filled, exec_avg,
                                       self.taker_fee, "taker", walk_avg,
                                       impact, participation, remaining,
                                       status, queue_ahead=0.0, note=note)
            # Not marketable: join the book. Queue ahead = depth on our
            # side at prices at-or-better than the limit.
            own = book.own_levels(side)
            better = (lambda p: p >= limit) if side > 0 else (lambda p: p <= limit)
            working.queue_ahead = sum(q for p, q in own if better(p))
            working.rested = True
            return None
        # Resting: the queue ahead is consumed by this tick's opposing
        # aggressive volume before we can fill.
        q_before = working.queue_ahead
        opp = book.opposing_vol(side)
        working.queue_ahead = max(0.0, q_before - opp)
        consumed_us = max(0.0, opp - q_before)
        through = (book.asks and book.asks[0][0] < limit) if side > 0 else \
                  (book.bids and book.bids[0][0] > limit)
        if not through or consumed_us <= EPS:
            return None  # touch is not a fill; queue ahead absorbed the volume
        # Strict trade-through AND the queue ahead is gone: maker fill at
        # the limit price. Passive fills add no market impact.
        filled = min(working.remaining, consumed_us)
        remaining = working.remaining - filled
        status = "FILLED" if remaining <= EPS else "PARTIALLY_FILLED"
        return self._base_fill(order, book, filled, limit, self.maker_fee,
                               "maker", limit, 0.0, 0.0, remaining, status,
                               queue_ahead=working.queue_ahead,
                               note="resting limit filled on strict trade-through")
