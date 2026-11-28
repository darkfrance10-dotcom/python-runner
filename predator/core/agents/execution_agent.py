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
import json
import logging

from ..config import Config
from ..execution import PaperAccount, Position
from ..execution_engine import (BookView, ExecutionEngine, Order,
                                WorkingOrder, split_twap)
from ..types import Tick
from .base import Agent
from .messages import (TOPIC_APPROVED, TOPIC_CLOSE_ALL, TOPIC_EQUITY,
                       TOPIC_FILL, TOPIC_FUNDING, TOPIC_SNAPSHOT)

log = logging.getLogger("predator.agents.execution")

EXECUTION_STATE_VERSION = 1


def execution_state_name(name: str) -> str:
    return f"core_execution_{name}"


class ExecutionAgent(Agent):
    name = "execution"
    topics = (TOPIC_APPROVED, TOPIC_SNAPSHOT, TOPIC_FUNDING, TOPIC_CLOSE_ALL)

    def __init__(self, bus=None, cfg: Config | None = None,
                 tp_bps: float = 40.0, sl_bps: float = 25.0, timeout_s: float = 5.0,
                 engine: ExecutionEngine | None = None,
                 store=None, name: str = "default"):
        super().__init__(bus, timeout_s=timeout_s)
        self.cfg = cfg or Config()
        self.tp_bps, self.sl_bps = tp_bps, sl_bps
        self.store = store
        self.state_name = execution_state_name(name)
        self.acct = PaperAccount(self.cfg.initial_capital, self.cfg.taker_fee)
        self.engine = engine or ExecutionEngine(
            taker_fee=self.cfg.taker_fee, maker_fee=self.cfg.maker_fee,
            impact_kappa_bps=self.cfg.impact_kappa_bps,
            twap_participation=self.cfg.twap_participation)
        self._working: WorkingOrder | None = None  # approved order in flight
        self._last_tick: Tick | None = None
        # Stage 12 — operator close-all request (order.close_all): a
        # pending request is executed on the NEXT snapshot tick, through
        # the same close path as a stop/target exit (never instantly
        # mid-tick: a close needs the tick's book for the exit price).
        # Stage 13: the request PERSISTS in the execution state
        # (state_dict / _load), so a relay restart between the request
        # and the next tick still closes the position on reload. The
        # accompanying risk.control halt also persists, so nothing new
        # can open in the meantime either way.
        self._close_requested: dict | None = None
        self.rejected_forgeries = 0
        self.fills: list[dict] = []
        self.funding_payments: list[dict] = []
        # Per-agent order sequence (was a module global in Stage 7): the
        # counter is part of the persisted state, so a relayed runtime
        # never reuses an order id issued before the restart.
        self._order_seq = itertools.count(1)
        if store is not None:
            self._load()

    # ------------------------------------------------------------ persistence (Stage 8)
    def state_dict(self) -> dict:
        pos = self.acct.pos
        working = None
        if self._working is not None:
            w, o = self._working, self._working.order
            working = {"order": {
                "order_id": o.order_id, "symbol": o.symbol, "side": o.side,
                "qty": o.qty, "order_type": o.order_type,
                "limit_price": o.limit_price, "tif": o.tif,
                "decision_ts": o.decision_ts,
                "latency_ticks": o.latency_ticks,
                "twap_slices": o.twap_slices,
                "max_participation": o.max_participation},
                "filled": w.filled, "queue_ahead": w.queue_ahead,
                "rested": w.rested, "rested_reported": w.rested_reported,
                "twap_child": w.twap_child,
                "twap_rollover": w.twap_rollover,
                "twap_slices": list(w.twap_slices), "status": w.status}
        return {"version": EXECUTION_STATE_VERSION,
                "cash": self.acct.cash, "fees_paid": self.acct.fees_paid,
                "equity": self.acct.equity, "peak": self.acct.peak,
                "position": (None if pos is None else {
                    "side": pos.side, "qty": pos.qty, "entry": pos.entry,
                    "stop": pos.stop, "target": pos.target,
                    "open_ts": pos.open_ts}),
                "ledger": list(self.acct.ledger),
                "funding_payments": list(self.funding_payments),
                "funding_total_paid": self.engine.funding.total_paid,
                "funding_unavailable": self.engine.funding.unavailable,
                "funding_payments_log": list(self.engine.funding.payments),
                "working": working,
                "close_requested": self._close_requested,
                "impact_window": dict(self.engine._impact),
                "fills": list(self.fills),
                "next_order_seq": self._next_order_seq(),
                "rejected_forgeries": self.rejected_forgeries}

    def _next_order_seq(self) -> int:
        """Peek the next order number without consuming it: the counter
        itself is an itertools.count, so scan the issued ids instead."""
        n = 0
        for f in self.fills:
            oid = str(f.get("order_id", ""))
            if oid.startswith("ord-"):
                try:
                    n = max(n, int(oid.split("-", 1)[1]))
                except ValueError:
                    pass
        if self._working is not None:
            oid = self._working.order.order_id
            if oid.startswith("ord-"):
                try:
                    n = max(n, int(oid.split("-", 1)[1]))
                except ValueError:
                    pass
        return n + 1

    def save(self, run_id: str = "") -> None:
        if self.store is None:
            return
        self.store.save_state(self.state_name, EXECUTION_STATE_VERSION,
                              json.dumps(self.state_dict()), run_id)

    def _load(self) -> None:
        rec = self.store.load_state(self.state_name,
                                    expected_version=EXECUTION_STATE_VERSION)
        if rec is None:
            return
        try:
            d = rec.payload_json()
            if d.get("version") != EXECUTION_STATE_VERSION:
                log.warning("execution: stored version %s, expected %s; ignoring",
                            d.get("version"), EXECUTION_STATE_VERSION)
                return
            self.acct.cash = float(d["cash"])
            self.acct.fees_paid = float(d["fees_paid"])
            self.acct.equity = float(d["equity"])
            self.acct.peak = float(d["peak"])
            pos = d.get("position")
            self.acct.pos = (None if pos is None else Position(
                side=int(pos["side"]), qty=float(pos["qty"]),
                entry=float(pos["entry"]), stop=float(pos["stop"]),
                target=float(pos["target"]), open_ts=int(pos["open_ts"])))
            self.acct.ledger = list(d.get("ledger", []))
            self.funding_payments = list(d.get("funding_payments", []))
            self.engine.funding.payments = list(
                d.get("funding_payments_log", d.get("funding_payments", [])))
            self.engine.funding.total_paid = float(
                d.get("funding_total_paid", 0.0))
            self.engine.funding.unavailable = int(
                d.get("funding_unavailable", 0))
            w = d.get("working")
            if w is not None:
                od = w["order"]
                order = Order(order_id=str(od["order_id"]),
                              symbol=str(od["symbol"]), side=int(od["side"]),
                              qty=float(od["qty"]),
                              order_type=str(od["order_type"]),
                              limit_price=(None if od["limit_price"] is None
                                           else float(od["limit_price"])),
                              tif=str(od["tif"]),
                              decision_ts=float(od["decision_ts"]),
                              latency_ticks=int(od["latency_ticks"]),
                              twap_slices=int(od["twap_slices"]),
                              max_participation=float(od["max_participation"]))
                self._working = WorkingOrder(
                    order=order, filled=float(w["filled"]),
                    queue_ahead=float(w["queue_ahead"]),
                    rested=bool(w["rested"]),
                    rested_reported=bool(w["rested_reported"]),
                    twap_child=int(w["twap_child"]),
                    twap_rollover=float(w["twap_rollover"]),
                    twap_slices=list(w["twap_slices"]),
                    status=str(w["status"]))
            self.engine._impact = {str(k): float(v)
                                   for k, v in d.get("impact_window", {}).items()}
            self.fills = list(d.get("fills", []))
            self._close_requested = d.get("close_requested")
            self.rejected_forgeries = int(d.get("rejected_forgeries", 0))
            self._order_seq = itertools.count(
                max(1, int(d.get("next_order_seq", 1))))
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            log.warning("execution: stored payload unusable (%s); starting fresh", e)
            self._working = None

    async def stop(self) -> None:
        self.save()
        await super().stop()

    # ------------------------------------------------------------ helpers
    def _stop_target(self, side: int, entry: float) -> tuple[float, float]:
        stop = entry - side * entry * self.sl_bps / 1e4
        target = entry + side * entry * self.tp_bps / 1e4
        return stop, target

    def _emit_fill(self, fill, symbol: str, correlation_id: str = "") -> None:
        d = fill.to_dict()
        d["symbol"] = symbol
        self.fills.append(d)
        # Durability (Stage 8): every fill is a ledger event — persist
        # immediately, so a relay restart never loses a fill that the
        # bus already delivered to SURVIVOR / ARBITER.
        self.save()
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
        self.save()
        return rec

    # ------------------------------------------------------------ operator close-all (Stage 12)
    def request_close_all(self, actor: str = "operator",
                          reason: str = "manual close-all") -> dict:
        """Record an operator close-all request. Executed on the NEXT
        snapshot tick via ``_close_position`` — the same ``acct.close``
        + ``order.fill`` path as a stop/target exit, so SURVIVOR /
        ARBITER / LOSS all see the close fill exactly as they see any
        other exit. Returns the pre-close state for the reply."""
        self._close_requested = {"actor": actor, "reason": reason}
        self.save()  # Stage 13: the request survives a relay restart —
        # on reload the close executes on the next snapshot tick.
        return self.close_all_status()

    def close_all_status(self) -> dict:
        pos = self.acct.pos
        return {
            "has_position": pos is not None,
            "position": (None if pos is None else {
                "side": pos.side, "qty": pos.qty, "entry": pos.entry,
                "open_ts": pos.open_ts}),
            "has_working_order": self._working is not None,
            "close_requested": self._close_requested is not None,
        }

    def _close_position(self, tick, symbol: str, reason: str,
                        correlation_id: str = "") -> dict | None:
        """Close the open position at this tick's book (the single
        close path: stop / target / time / manual_close_all all land
        here). Returns the close-fill record, or None when no position
        is open."""
        pos = self.acct.pos
        if pos is None:
            return None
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
        self.save()
        if self.bus is not None:
            self.emit(TOPIC_FILL, fill, ts=float(tick.ts),
                      correlation_id=correlation_id)
        return fill

    def _cancel_working(self, tick, symbol: str, note: str,
                        correlation_id: str = "") -> None:
        """Cancel the working order (if any) with a CANCELLED fill record."""
        if self._working is None:
            return
        order = self._working.order
        book = BookView(ts=float(tick.ts), bids=tick.bids, asks=tick.asks,
                        buy_vol=tick.buy_vol, sell_vol=tick.sell_vol)
        fill = self.engine.empty_fill(
            order, book, "CANCELLED",
            remaining=self._working.remaining, note=note)
        self._emit_fill(fill, symbol, correlation_id)
        self._finish_working()

    # ------------------------------------------------------------ messages
    async def on_message(self, msg) -> None:
        p = msg.payload
        if msg.topic == TOPIC_FUNDING:
            self.apply_funding(str(p.get("symbol", "BTCUSDT")),
                               p.get("rate"), float(p.get("ts", 0.0)))
            return
        if msg.topic == TOPIC_CLOSE_ALL:
            # Operator close-all (Stage 12, via the Telegram panel):
            # record the request; the close itself happens on the next
            # snapshot tick, on that tick's book (see _close_position).
            self.request_close_all(actor=str(p.get("actor", "operator")),
                                   reason=str(p.get("reason", "manual close-all")))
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
                order_id=f"ord-{next(self._order_seq)}",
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
        # 0) GTC expiry (Stage 8 — v1's 30 s TTL, Config.gtc_ttl_s): a
        # resting GTC limit older than the TTL is CANCELLED on this tick
        # and can never fill afterwards — not on this tick, not on a
        # later trade-through. Checked BEFORE execution, on event time.
        if (self._working is not None
                and self._working.order.order_type == "limit"
                and self._working.order.tif == "GTC"
                and tick.ts - self._working.order.decision_ts > self.cfg.gtc_ttl_s):
            order = self._working.order
            fill = self.engine.empty_fill(
                order, book, "CANCELLED",
                remaining=self._working.remaining,
                note=(f"GTC expired after {self.cfg.gtc_ttl_s:g}s "
                      f"(decision ts {order.decision_ts:g}, tick {tick.ts}) "
                      f"— cancelled, never fills after expiry"))
            self._emit_fill(fill, symbol, msg.correlation_id)
            self._finish_working()
        # 1) execute the working order on THIS tick's book — only once
        # the latency gate has passed (tick.ts >= arrival_ts).
        if self._working is not None and tick.ts >= self._working.order.arrival_ts:
            self._execute_working(book, symbol, msg.correlation_id)
        # 1b) operator close-all (Stage 12): a pending request cancels
        # the working order (if it survived step 1) and closes the open
        # position through the normal close path — same ledger entry,
        # same order.fill, same SURVIVOR/LOSS visibility as a stop exit.
        if self._close_requested is not None:
            self._cancel_working(
                tick, symbol,
                f"cancelled by operator close-all "
                f"(actor {self._close_requested['actor']})",
                msg.correlation_id)
            self._close_position(tick, symbol, "manual_close_all",
                                 msg.correlation_id)
            self._close_requested = None
            self.save()  # Stage 13: persist the cleared flag, so a
            # relay reload does not re-execute an already-served close.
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
                self._close_position(tick, symbol, reason,
                                     msg.correlation_id)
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
