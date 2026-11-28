"""Stage 7 — EXECUTION agent (Part 4 / Part 9, paper leg).

Entry/exit optimization — wraps ``core/execution_engine.py``
(``ExecutionEngine``: market/limit fills, queue priority, partial fills,
market impact, latency, funding) on top of ``core/execution.py``
``PaperAccount`` (cash / ledger / position bookkeeping). Receives
intended orders and returns simulated fills; NEVER bypasses SURVIVOR:

- It subscribes ONLY to ``order.approved`` (never to ``decision``). A
  decision that SURVIVOR vetoed produces no ``order.approved`` message,
  so there is no code path from a vetoed decision to a fill.
- An ``order.approved`` message is accepted ONLY when it carries
  ``survivor_approved: True``. A forged approval without the flag is
  ignored and counted (``rejected_forgeries``) — the test proves it.
  The veto gate holds for EVERY order type / path added in Stage 7
  (market, limit, IOC/FOK, TWAP): all of them enter through this one
  ``order.approved`` handler, and there is no other entry point.
- Orders execute on the FIRST snapshot with ``ts >= decision_ts +
  latency_ticks`` (``Config.latency_ticks`` = 1), never on the decision
  tick's book. A fill uses ONLY that tick's book (or, for resting /
  TWAP orders, later ticks' books) — no future information.
- Fill records carry the FILLED qty (``qty`` / ``filled_qty``) with the
  requested qty kept separately (``requested_qty``) — the Stage 6
  §12.7 bug fix. SURVIVOR / ARBITER therefore track exactly the
  notional that filled. Close fills carry the EXIT price from the
  ledger (the old code reported the entry price — fixed here too).
- Order types (all from the ``order.approved`` payload; absent fields
  default to an immediate market order, the Stage 4/5/6 contract):
  ``order_type`` market | limit, ``limit_price``, ``tif`` GTC | IOC |
  FOK, ``execution`` immediate | twap, ``twap_slices``.
  A GTC limit that is not marketable on arrival rests across ticks;
  IOC fills what it can on the arrival tick and cancels the rest; FOK
  fills everything on the arrival tick or nothing at all. TWAP splits
  the parent into N child market orders, one per tick, each capped by
  ``twap_participation``; unfilled child qty rolls to the next child.
- Funding: ``market.funding`` messages (OKX funding rate) accrue funding
  on the open position via the engine's ``FundingLedger``; a ``None``
  rate is recorded as unavailable and charges 0 — never invented.
  ``apply_funding`` is the direct entry point for the Stage 8 runtime.

Emits ``order.fill`` (open + close, with filled qty / avg price / fees /
slippage / impact / remaining qty / status) and ``account.equity`` after
every snapshot, so SURVIVOR always marks from real fills, never from a
stale number. PAPER ONLY — no live order placement code exists anywhere
in this module.
"""
from __future__ import annotations

import itertools

from ..config import Config
from ..execution import PaperAccount
from ..execution_engine import (BookView, ExecutionEngine, Order,
                                WorkingOrder, split_twap)
from ..types import Tick
from .base import Agent
from .messages import (TOPIC_APPROVED, TOPIC_EQUITY, TOPIC_FILL,
                       TOPIC_FUNDING, TOPIC_SNAPSHOT)

_ORDER_SEQ = itertools.count(1)


class ExecutionAgent(Agent):
    name = "execution"
    topics = (TOPIC_APPROVED, TOPIC_SNAPSHOT, TOPIC_FUNDING)

    def __init__(self, bus=None, cfg: Config | None = None,
                 tp_bps: float = 40.0, sl_bps: float = 25.0, timeout_s: float = 5.0,
                 engine: ExecutionEngine | None = None):
        super().__init__(bus, timeout_s=timeout_s)
        self.cfg = cfg or Config()
        self.tp_bps, self.sl_bps = tp_bps, sl_bps
        self.acct = PaperAccount(self.cfg.initial_capital, self.cfg.taker_fee)
        self.engine = engine or ExecutionEngine(
            taker_fee=self.cfg.taker_fee, maker_fee=self.cfg.maker_fee,
            impact_kappa_bps=self.cfg.impact_kappa_bps,
            twap_participation=self.cfg.twap_participation)
        self._working: WorkingOrder | None = None  # approved order in flight
        self._last_tick: Tick | None = None
        self.rejected_forgeries = 0
        self.fills: list[dict] = []
        self.funding_payments: list[dict] = []

    # ------------------------------------------------------------ helpers
    def _stop_target(self, side: int, entry: float) -> tuple[float, float]:
        stop = entry - side * entry * self.sl_bps / 1e4
        target = entry + side * entry * self.tp_bps / 1e4
        return stop, target

    def _emit_fill(self, fill, symbol: str, correlation_id: str = "") -> None:
        d = fill.to_dict()
        d["symbol"] = symbol
        self.fills.append(d)
        if self.bus is not None:
            self.emit(TOPIC_FILL, d, ts=float(fill.ts),
                      correlation_id=correlation_id)

    def _open_from_fill(self, fill, ts: int) -> None:
        """Book a fill into the account: open on the first fill of a
        parent order, add to the position on later fills (TWAP children,
        limit remainders). Stops/targets are set from the FIRST fill's
        entry and never move (AUDIT.md §13)."""
        if self.acct.pos is None:
            stop, target = self._stop_target(fill.side, fill.avg_price)
            self.acct.open_filled(fill.side, fill.filled_qty, fill.avg_price,
                                  fill.fee_rate, ts, stop, target)
        else:
            self.acct.add_to_position(fill.filled_qty, fill.avg_price,
                                      fill.fee_rate)

    def _finish_working(self) -> None:
        if self._working is not None:
            self.engine.end_window(self._working.order.symbol)
        self._working = None

    # ------------------------------------------------------------ funding
    def apply_funding(self, symbol: str, rate: float | None,
                      ts: float) -> dict | None:
        """Accrue one funding interval on the open position in ``symbol``.
        Returns the payment record, or None when no position is open.
        A ``None`` rate records 'unavailable' and charges 0."""
        if self.acct.pos is None:
            return None
        pos = self.acct.pos
        rec = self.engine.funding.accrue(symbol, pos.side, pos.qty,
                                         pos.entry, rate, ts)
        self.funding_payments.append(rec)
        if rec["payment"]:
            self.acct.cash -= rec["payment"]
        return rec

    # ------------------------------------------------------------ messages
    async def on_message(self, msg) -> None:
        p = msg.payload
        if msg.topic == TOPIC_FUNDING:
            self.apply_funding(str(p.get("symbol", "BTCUSDT")),
                               p.get("rate"), float(p.get("ts", 0.0)))
            return
        if msg.topic == TOPIC_APPROVED:
            # The veto-proof gate: only SURVIVOR-approved orders exist here.
            if not p.get("survivor_approved"):
                self.rejected_forgeries += 1
                return
            if self.acct.pos is not None or self._working is not None:
                return  # one position at a time (core discipline)
            # TWAP splits a MARKET parent into child market orders; a
            # limit parent with execution=twap is accepted as a plain
            # limit order (TWAP children are always aggressive — a
            # passive TWAP is not modeled in this stage).
            otype = str(p.get("order_type", "market"))
            twap = int(p.get("twap_slices", 1)) \
                if str(p.get("execution", "immediate")) == "twap" \
                and otype == "market" else 1
            order = Order(
                order_id=f"ord-{next(_ORDER_SEQ)}",
                symbol=str(p.get("symbol", "BTCUSDT")),
                side=int(p["side"]), qty=float(p["qty"]),
                order_type=otype,
                limit_price=(float(p["limit_price"])
                             if p.get("limit_price") is not None else None),
                tif=str(p.get("tif", "GTC")),
                decision_ts=float(p["ts"]),
                latency_ticks=self.cfg.latency_ticks,
                twap_slices=twap,
                max_participation=1.0)
            working = WorkingOrder(order=order)
            if order.twap_slices > 1:
                working.twap_slices = split_twap(order.qty, order.twap_slices)
            self.engine.begin_window(order.symbol)
            self._working = working
            return
        if msg.topic != TOPIC_SNAPSHOT:
            return
        tick = Tick(ts=int(p["ts"]),
                    bids=tuple((float(a), float(b)) for a, b in p["bids"]),
                    asks=tuple((float(a), float(b)) for a, b in p["asks"]),
                    buy_vol=float(p["buy_vol"]), sell_vol=float(p["sell_vol"]))
        self._last_tick = tick
        self.last_tick_ts = float(p["ts"])
        symbol = str(p.get("symbol", "BTCUSDT"))
        book = BookView(ts=float(tick.ts), bids=tick.bids, asks=tick.asks,
                        buy_vol=tick.buy_vol, sell_vol=tick.sell_vol)
        # 1) execute the working order on THIS tick's book — only once
        # the latency gate has passed (tick.ts >= arrival_ts).
        if self._working is not None and tick.ts >= self._working.order.arrival_ts:
            self._execute_working(book, symbol, msg.correlation_id)
        # 2) manage the open position (stop / target / time exit).
        if self.acct.pos is not None:
            pos = self.acct.pos
            hit_stop = ((tick.bids[0][0] <= pos.stop) if pos.side > 0
                        else (tick.asks[0][0] >= pos.stop))
            hit_tp = ((tick.bids[0][0] >= pos.target) if pos.side > 0
                      else (tick.asks[0][0] <= pos.target))
            reason = None
            if hit_stop:
                reason = "stop"
            elif hit_tp:
                reason = "target"
            elif tick.ts - pos.open_ts >= self.cfg.horizon:
                reason = "time"
            if reason is not None:
                qty, entry = pos.qty, pos.entry
                self.acct.close(tick, reason)
                exit_px = self.acct.ledger[-1]["exit"] if self.acct.ledger else entry
                mid = tick.mid
                slip = ((exit_px - mid) / mid * 1e4 if pos.side > 0
                        else (mid - exit_px) / mid * 1e4) if mid else 0.0
                fill = {"symbol": symbol, "ts": tick.ts, "kind": "close",
                        "side": pos.side, "qty": qty, "requested_qty": qty,
                        "filled_qty": qty, "price": exit_px,
                        "avg_price": exit_px, "fee": qty * exit_px * self.cfg.taker_fee,
                        "fee_rate": self.cfg.taker_fee, "liquidity": "taker",
                        "slippage_bps": round(slip, 4),
                        "walk_slippage_bps": round(slip, 4),
                        "impact_bps": 0.0, "participation": 1.0,
                        "remaining_qty": 0.0, "status": "FILLED",
                        "queue_ahead": 0.0, "twap_child": None,
                        "reason": reason,
                        "pnl": self.acct.ledger[-1]["pnl"] if self.acct.ledger else 0.0,
                        "note": ""}
                self.fills.append(fill)
                if self.bus is not None:
                    self.emit(TOPIC_FILL, fill, ts=float(tick.ts),
                              correlation_id=msg.correlation_id)
        # 3) mark + publish equity (SURVIVOR's input).
        equity = self.acct.mark(tick)
        self.emit(TOPIC_EQUITY, {"symbol": symbol, "ts": tick.ts,
                                 "equity": equity, "peak": self.acct.peak,
                                 "cash": self.acct.cash,
                                 "funding_paid": self.engine.funding.total_paid,
                                 "has_position": self.acct.pos is not None},
                  ts=float(tick.ts), correlation_id=msg.correlation_id)

    # ------------------------------------------------------------ execution
    def _execute_working(self, book: BookView, symbol: str,
                         correlation_id: str) -> None:
        w = self._working
        assert w is not None
        order = w.order
        if order.order_type == "limit" and order.tif == "FOK" and not w.rested \
                and w.filled <= 0:
            # Fill-or-kill is decided on the ARRIVAL tick only: the whole
            # qty must be fillable now, or nothing fills at all.
            if self.engine.arrival_fillable_qty(order, book) < order.qty - 1e-12:
                fill = self.engine.empty_fill(
                    order, book, "CANCELLED",
                    note="FOK: arrival book cannot fill the full qty — nothing filled")
                self._emit_fill(fill, symbol, correlation_id)
                self._finish_working()
                return
        if order.twap_slices > 1:
            self._execute_twap_child(w, book, symbol, correlation_id)
            return
        if order.order_type == "market":
            fill = self.engine.execute_market(order, book)
            if fill.filled_qty > 0:
                self._open_from_fill(fill, int(book.ts))
            self._emit_fill(fill, symbol, correlation_id)
            # A market order never rests: filled, partially filled on an
            # exhausted book, or rejected — the parent is done either way.
            self._finish_working()
            return
        # Limit order.
        fill = self.engine.evaluate_limit(w, book)
        if fill is not None:
            # Decide the FINAL status BEFORE emitting: one fill event, one
            # bus message. (Emitting PARTIALLY_FILLED and then a CANCELLED
            # for the same fill would make SURVIVOR count the qty twice.)
            if fill.filled_qty > 0:
                self._open_from_fill(fill, int(book.ts))
            w.filled += fill.filled_qty
            if fill.status == "FILLED":
                self._emit_fill(fill, symbol, correlation_id)
                self._finish_working()
                return
            if order.tif in ("IOC", "FOK"):
                # IOC: whatever filled on the arrival tick is all there
                # is — the remainder is cancelled with this same record.
                fill.status = "CANCELLED"
                fill.note = (fill.note + " | remainder cancelled (IOC)").strip(" |")
                self._emit_fill(fill, symbol, correlation_id)
                self._finish_working()
                return
            # GTC partial: the remainder keeps working.
            w.status = "PARTIALLY_FILLED"
            self._emit_fill(fill, symbol, correlation_id)
            return
        # No fill this tick.
        if order.tif in ("IOC", "FOK"):
            # IOC/FOK that did not fill on the arrival tick: cancelled.
            fill = self.engine.empty_fill(
                order, book, "CANCELLED",
                note=f"{order.tif}: no fill on the arrival tick — cancelled")
            self._emit_fill(fill, symbol, correlation_id)
            self._finish_working()
            return
        # GTC resting with no fill: report WORKING once, then wait.
        if w.rested and not w.rested_reported:
            w.rested_reported = True
            fill = self.engine.empty_fill(
                order, book, "WORKING", queue_ahead=w.queue_ahead,
                remaining=w.remaining,
                note="resting at the limit — touch is not a fill")
            self._emit_fill(fill, symbol, correlation_id)

    def _execute_twap_child(self, w: WorkingOrder, book: BookView,
                            symbol: str, correlation_id: str) -> None:
        order = w.order
        idx = w.twap_child
        planned = w.twap_slices[idx] + w.twap_rollover
        child = Order(order_id=order.order_id, symbol=order.symbol,
                      side=order.side, qty=planned, order_type="market",
                      decision_ts=order.decision_ts,
                      latency_ticks=order.latency_ticks,
                      max_participation=self.cfg.twap_participation)
        # The child's arrival gate is the parent's: it may only use books
        # at/after the parent's arrival tick (already enforced by the
        # caller) — the child's own arrival_ts equals the parent's.
        fill = self.engine.execute_market(child, book,
                                          max_participation=self.cfg.twap_participation,
                                          twap_child=idx + 1)
        # Report the child against the PARENT order's requested qty.
        fill.order_id = order.order_id
        fill.requested_qty = order.qty
        fill.remaining_qty = max(0.0, w.remaining - fill.filled_qty)
        if fill.filled_qty > 0:
            self._open_from_fill(fill, int(book.ts))
            w.filled += fill.filled_qty
        # Unfilled child qty rolls into the next child (except after the
        # last child, where the cap-bound remainder is left unfilled).
        w.twap_rollover = max(0.0, planned - fill.filled_qty)
        w.twap_child += 1
        last = w.twap_child >= len(w.twap_slices)
        if last:
            fill.status = "FILLED" if w.remaining <= 1e-12 else "PARTIALLY_FILLED"
            if w.remaining > 1e-12:
                fill.note = (fill.note + " | TWAP complete — remainder left "
                             "unfilled under the participation cap").strip(" |")
            self._emit_fill(fill, symbol, correlation_id)
            self._finish_working()
            return
        fill.status = "PARTIALLY_FILLED"
        fill.note = (fill.note + f" | TWAP child {idx + 1}/"
                     f"{len(w.twap_slices)}").strip(" |")
        self._emit_fill(fill, symbol, correlation_id)
