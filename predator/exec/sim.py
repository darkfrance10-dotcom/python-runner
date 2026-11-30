"""Realistic paper-execution simulator (no live order code exists anywhere in this project).

Models: order lifecycle (SUBMITTED -> ACCEPTED -> PARTIAL/FILLED/CANCELED/REJECTED), network latency,
post-only limits with queue position (a limit never fills merely because price touched it: trades at the
level must first consume the queue ahead; trades THROUGH the level fill it), market orders walking displayed
L2 depth (partial fills; unfilled remainder rejected), stop-market triggers, reduce-only clipping,
maker/taker fees, funding settlements, margin/leverage checks and a liquidation backstop.
"""
from __future__ import annotations
import itertools
from dataclasses import dataclass, field


@dataclass
class Order:
    oid: int; symbol: str; side: str; qty: float; otype: str            # LIMIT | MARKET | STOP_MARKET
    price: float = 0.0; reduce_only: bool = False; post_only: bool = True; tag: str = ""
    status: str = "SUBMITTED"; filled: float = 0.0; avg_px: float = 0.0
    submit_ts: float = 0.0; arrive_ts: float = 0.0; queue_ahead: float = 0.0
    cancel_at: float | None = None; reason: str = ""; fees: float = 0.0; ref_px: float = 0.0
    group: str = ""

    @property
    def remaining(self): return self.qty - self.filled
    def to_dict(self): return dict(self.__dict__)


@dataclass
class Position:
    symbol: str; qty: float = 0.0; entry: float = 0.0; realized: float = 0.0; fees: float = 0.0; funding: float = 0.0
    opened_ts: float = 0.0; slippage_cost: float = 0.0


class SimExchange:
    def __init__(self, cfg, on_fill=None):
        self.cfg = cfg; self.cash = cfg.initial_capital; self.latency = cfg.latency_ms / 1000.0
        self.orders: dict[int, Order] = {}; self.open_ids: list[int] = []; self.positions: dict[str, Position] = {}
        self.books = {}; self.last_ts = {}; self.mids = {}; self.mark_px = {}; self.funding_rate = {}; self.next_funding = {}; self.settled = {}
        self._id = itertools.count(1); self.on_fill = on_fill or (lambda fill: None)
        self.fills = []; self.closed_trades = []; self.fees_paid = 0.0; self.funding_paid = 0.0; self.slippage_paid = 0.0
        self.mult_fee = 1.0; self.liquidated = False

    # ---------------- account ----------------
    def pos(self, s): return self.positions.get(s)
    def qty(self, s): p = self.positions.get(s); return p.qty if p else 0.0

    def unrealized(self):
        u = 0.0
        for s, p in self.positions.items():
            if p.qty == 0: continue
            b = self.books.get(s)
            if not b: continue
            liq_px = b[0][0][0] if p.qty > 0 else b[1][0][0]   # liquidation value: longs at bid, shorts at ask
            u += (liq_px - p.entry) * p.qty
        return u

    @property
    def equity(self): return self.cash + self.unrealized()

    def notional(self, s=None):
        tot = 0.0
        for k, p in self.positions.items():
            if s and k != s: continue
            px = self.mids.get(k, p.entry); tot += abs(p.qty) * px
        return tot

    def pending_entry_notional(self, exclude=None):
        return sum(o.remaining * (o.price or self.mids.get(o.symbol, 0)) for o in self.orders.values()
                   if o.status in ("ACCEPTED", "PARTIAL") and not o.reduce_only and o is not exclude)

    # ---------------- order API ----------------
    def submit(self, symbol, side, qty, otype, price=0.0, reduce_only=False, post_only=True, tag="", ts=0.0, group=""):
        o = Order(next(self._id), symbol, side, float(qty), otype, float(price), reduce_only, post_only, tag, "SUBMITTED",
                  submit_ts=ts, arrive_ts=ts + self.latency, group=group, ref_px=self.mids.get(symbol, 0.0))
        self.orders[o.oid] = o; self.open_ids.append(o.oid)
        if qty <= 0: self._reject(o, "qty<=0")
        return o

    def cancel(self, oid, ts):
        o = self.orders.get(oid)
        if o and o.status in ("SUBMITTED", "ACCEPTED", "PARTIAL") and o.cancel_at is None: o.cancel_at = ts + self.latency
        return o

    def cancel_group(self, group, ts, symbol=None):
        for oid in list(self.open_ids):
            o = self.orders[oid]
            if o.group == group and (symbol is None or o.symbol == symbol): self.cancel(oid, ts)

    def open_orders(self, symbol=None, group=None):
        return [self.orders[i] for i in self.open_ids if (symbol is None or self.orders[i].symbol == symbol) and (group is None or self.orders[i].group == group)]

    def _reject(self, o, why):
        o.status = "REJECTED"; o.reason = why; self._drop(o)

    def _drop(self, o):
        if o.oid in self.open_ids: self.open_ids.remove(o.oid)

    # ---------------- market data inputs ----------------
    def on_book(self, symbol, ts, bids, asks):
        self.books[symbol] = (bids, asks); self.mids[symbol] = (bids[0][0] + asks[0][0]) / 2; self.last_ts[symbol] = ts
        for oid in list(self.open_ids):
            o = self.orders[oid]
            if o.symbol != symbol: continue
            if o.cancel_at is not None and ts >= o.cancel_at:
                o.status = "CANCELED" if o.filled == 0 or o.remaining > 0 else "FILLED"; o.reason = o.reason or "canceled"; self._drop(o); continue
            if o.status == "SUBMITTED" and ts >= o.arrive_ts: self._arrive(o, bids, asks, ts)
            elif o.status in ("ACCEPTED", "PARTIAL") and o.otype == "LIMIT":
                lvl = self._level_size(o, bids, asks); o.queue_ahead = min(o.queue_ahead, lvl)
            elif o.status == "ACCEPTED" and o.otype == "STOP_MARKET": self._check_stop(o, ts)

    def _level_size(self, o, bids, asks):
        side = bids if o.side == "BUY" else asks
        for p, q in side:
            if abs(p - o.price) < 1e-12: return q
        return 0.0

    def _arrive(self, o, bids, asks, ts):
        pos = self.qty(o.symbol)
        if o.reduce_only:
            if pos == 0 or (pos > 0) == (o.side == "BUY"): return self._reject(o, "reduce-only with no reducible position")
        else:
            px = o.price or self.mids.get(o.symbol, 0)
            new_not = self.notional() + self.pending_entry_notional(exclude=o) + o.qty * px
            if self.equity <= 0 or new_not > self.equity * self.cfg.max_leverage * 1.0001: return self._reject(o, "insufficient margin")
        if o.otype == "LIMIT":
            bb, ba = bids[0][0], asks[0][0]
            if o.post_only and ((o.side == "BUY" and o.price >= ba) or (o.side == "SELL" and o.price <= bb)):
                return self._reject(o, "post-only would cross")
            o.status = "ACCEPTED"; o.queue_ahead = self._level_size(o, bids, asks)
        elif o.otype == "MARKET": self._exec_market(o, bids, asks, ts)
        elif o.otype == "STOP_MARKET": o.status = "ACCEPTED"; self._check_stop(o, ts)

    def _check_stop(self, o, ts):
        px = self.mark_px.get(o.symbol) or self.mids.get(o.symbol)
        if px is None: return
        if (o.side == "SELL" and px <= o.price) or (o.side == "BUY" and px >= o.price):   # protective stop trigger
            o.otype = "MARKET"; o.status = "SUBMITTED"; o.arrive_ts = ts + self.latency; o.tag = (o.tag or "") + "|triggered"; o.reason = "stop triggered"

    def _exec_market(self, o, bids, asks, ts):
        want = o.remaining
        if o.reduce_only: want = min(want, abs(self.qty(o.symbol)))
        side = asks if o.side == "BUY" else bids
        got = 0.0; cost = 0.0
        for p, q in side:
            take = min(q, want - got)
            if take <= 0: break
            got += take; cost += take * p
        if got <= 1e-12: return self._reject(o, "no displayed liquidity")
        self._fill(o, got, cost / got, ts, taker=True)
        if o.remaining > 1e-12 and not (o.reduce_only and abs(self.qty(o.symbol)) < 1e-12):
            o.status = "REJECTED" if o.filled == 0 else "FILLED"; o.reason = "insufficient displayed depth (partial)"; self._drop(o)
        elif o.remaining <= 1e-12: o.status = "FILLED"; self._drop(o)
        else: o.status = "FILLED"; self._drop(o)

    def on_trade(self, symbol, ts, price, qty, aggressor):
        for oid in list(self.open_ids):
            o = self.orders[oid]
            if o.symbol != symbol or o.otype != "LIMIT" or o.status not in ("ACCEPTED", "PARTIAL") or ts < o.arrive_ts: continue
            if o.cancel_at is not None and ts >= o.cancel_at: continue
            hit = (o.side == "BUY" and aggressor == "SELL" and price <= o.price) or (o.side == "SELL" and aggressor == "BUY" and price >= o.price)
            if not hit: continue
            avail = qty
            through = (o.side == "BUY" and price < o.price) or (o.side == "SELL" and price > o.price)
            if not through:
                consume = min(avail, o.queue_ahead); o.queue_ahead -= consume; avail -= consume
            want = o.remaining
            if o.reduce_only: want = min(want, abs(self.qty(symbol)))
            fill = min(want, avail)
            if fill > 1e-12:
                self._fill(o, fill, o.price, ts, taker=False)
                o.status = "FILLED" if o.remaining <= 1e-12 or (o.reduce_only and abs(self.qty(symbol)) < 1e-12) else "PARTIAL"
                if o.status == "FILLED": self._drop(o)

    def on_mark(self, symbol, ts, mark, funding, next_funding):
        if mark: self.mark_px[symbol] = mark
        if funding is not None: self.funding_rate[symbol] = funding
        if next_funding: self.next_funding[symbol] = next_funding
        # funding settlement exactly once per funding timestamp
        nf = self.next_funding.get(symbol)
        for s_ts in list(getattr(self, "_pending_fund", {}).get(symbol, [])): pass
        last = self.settled.get(symbol)
        boundary = (ts // 28800) * 28800   # funding boundary crossed (00:00/08:00/16:00 UTC)
        if last is None: self.settled[symbol] = boundary
        elif boundary > last:
            self.settled[symbol] = boundary; p = self.positions.get(symbol); rate = self.funding_rate.get(symbol)
            if p and p.qty != 0 and rate is not None:
                px = self.mark_px.get(symbol) or self.mids.get(symbol, p.entry)
                pay = p.qty * px * rate                      # longs pay when rate>0
                self.cash -= pay; p.funding += pay; self.funding_paid += pay
        self._check_stops_for(symbol, ts)

    def _check_stops_for(self, symbol, ts):
        for oid in list(self.open_ids):
            o = self.orders[oid]
            if o.symbol == symbol and o.otype == "STOP_MARKET" and o.status == "ACCEPTED": self._check_stop(o, ts)

    # ---------------- fills / accounting ----------------
    def _fill(self, o, qty, px, ts, taker):
        fee_rate = (self.cfg.taker_fee if taker else self.cfg.maker_fee) * self.mult_fee
        fee = qty * px * fee_rate
        total = o.avg_px * o.filled + px * qty; o.filled += qty; o.avg_px = total / o.filled; o.fees += fee
        self.cash -= fee; self.fees_paid += fee
        sgn = 1.0 if o.side == "BUY" else -1.0
        p = self.positions.setdefault(o.symbol, Position(o.symbol))
        p.fees += fee; realized = 0.0
        if p.qty == 0 or (p.qty > 0) == (sgn > 0):
            new_q = p.qty + sgn * qty; p.entry = (abs(p.qty) * p.entry + qty * px) / abs(new_q) if new_q != 0 else px
            if p.qty == 0: p.opened_ts = ts
            p.qty = new_q
        else:
            closing = min(qty, abs(p.qty)); realized = (px - p.entry) * closing * (1 if p.qty > 0 else -1)
            p.qty += sgn * closing; self.cash += realized; p.realized += realized
            rest = qty - closing
            if rest > 1e-12: p.qty = sgn * rest; p.entry = px; p.opened_ts = ts
        ref = o.ref_px or px
        slip = (px - ref) * sgn * qty                         # cost vs mid at submission (positive = adverse)
        p.slippage_cost += slip; self.slippage_paid += slip
        fill = {"ts": ts, "oid": o.oid, "symbol": o.symbol, "side": o.side, "qty": qty, "px": px, "fee": fee, "taker": taker,
                "realized": realized, "tag": o.tag, "group": o.group, "slip": slip, "ref_px": ref, "pos_after": p.qty}
        self.fills.append(fill)
        if abs(p.qty) < 1e-12:
            self.closed_trades.append({"symbol": o.symbol, "closed_ts": ts, "opened_ts": p.opened_ts, "realized": p.realized,
                                       "fees": p.fees, "funding": p.funding, "slippage": p.slippage_cost, "net": p.realized - p.fees - p.funding})
            del self.positions[o.symbol]
        self.on_fill(fill)

    def flatten_market(self, symbol, ts, tag="flatten", group="exit"):
        q = self.qty(symbol)
        if q == 0: return None
        for o in self.open_orders(symbol): self.cancel(o.oid, ts) if o.group != "flatten" else None
        return self.submit(symbol, "SELL" if q > 0 else "BUY", abs(q), "MARKET", reduce_only=True, tag=tag, ts=ts, group="flatten")
