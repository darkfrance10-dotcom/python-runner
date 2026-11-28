"""Stage 4 — EXECUTION agent (Part 4 / Part 9, paper leg).

Entry/exit optimization — wraps ``core/execution.py`` ``PaperAccount``
(book-walk fills, fees, partial fills). Receives intended orders and
returns simulated fills; NEVER bypasses SURVIVOR:

- It subscribes ONLY to ``order.approved`` (never to ``decision``). A
  decision that SURVIVOR vetoed produces no ``order.approved`` message,
  so there is no code path from a vetoed decision to a fill.
- An ``order.approved`` message is accepted ONLY when it carries
  ``survivor_approved: True``. A forged approval without the flag is
  ignored and counted (``rejected_forgeries``) — the test proves it.
- Orders execute on the NEXT snapshot's book (latency), never the signal
  tick's book (the causal discipline of ``core/backtest.py``). Open
  positions are managed against each snapshot: stop / target / time exit
  (horizon ticks), exactly as the backtest manages them.

Emits ``order.fill`` (open + close, with price/qty/fees) and
``account.equity`` after every snapshot, so SURVIVOR always marks from
real fills, never from a stale number. PAPER ONLY — no live order
placement code exists anywhere in this module.
"""
from __future__ import annotations

from ..config import Config
from ..execution import PaperAccount
from ..types import Tick
from .base import Agent
from .messages import TOPIC_APPROVED, TOPIC_EQUITY, TOPIC_FILL, TOPIC_SNAPSHOT


class ExecutionAgent(Agent):
    name = "execution"
    topics = (TOPIC_APPROVED, TOPIC_SNAPSHOT)

    def __init__(self, bus=None, cfg: Config | None = None,
                 tp_bps: float = 40.0, sl_bps: float = 25.0, timeout_s: float = 5.0):
        super().__init__(bus, timeout_s=timeout_s)
        self.cfg = cfg or Config()
        self.tp_bps, self.sl_bps = tp_bps, sl_bps
        self.acct = PaperAccount(self.cfg.initial_capital, self.cfg.taker_fee)
        self._pending: dict | None = None  # approved order awaiting next tick
        self._last_tick: Tick | None = None
        self.rejected_forgeries = 0
        self.fills: list[dict] = []

    async def on_message(self, msg) -> None:
        p = msg.payload
        if msg.topic == TOPIC_APPROVED:
            # The veto-proof gate: only SURVIVOR-approved orders exist here.
            if not p.get("survivor_approved"):
                self.rejected_forgeries += 1
                return
            if self.acct.pos is not None or self._pending is not None:
                return  # one position at a time (core discipline)
            self._pending = {"side": int(p["side"]), "qty": float(p["qty"]),
                             "price_ref": float(p.get("price_ref") or 0.0),
                             "decision_id": p.get("decision_id", ""),
                             "ts": float(p["ts"])}
            return
        if msg.topic != TOPIC_SNAPSHOT:
            return
        tick = Tick(ts=int(p["ts"]),
                    bids=tuple((float(a), float(b)) for a, b in p["bids"]),
                    asks=tuple((float(a), float(b)) for a, b in p["asks"]),
                    buy_vol=float(p["buy_vol"]), sell_vol=float(p["sell_vol"]))
        self._last_tick = tick
        self.last_tick_ts = float(p["ts"])
        # 1) execute the pending order on THIS tick's book (latency).
        if self._pending is not None:
            pend = self._pending
            self._pending = None
            e = tick.asks[0][0] if pend["side"] > 0 else tick.bids[0][0]
            stop = e - pend["side"] * e * self.sl_bps / 1e4
            target = e + pend["side"] * e * self.tp_bps / 1e4
            if self.acct.open(pend["side"], pend["qty"], tick, stop, target):
                fill = {"symbol": p["symbol"], "ts": tick.ts, "kind": "open",
                        "side": pend["side"], "qty": pend["qty"],
                        "price": self.acct.pos.entry if self.acct.pos else e,
                        "decision_id": pend["decision_id"]}
                self.fills.append(fill)
                self.emit(TOPIC_FILL, fill, ts=float(tick.ts),
                          correlation_id=msg.correlation_id)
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
                entry = pos.entry
                self.acct.close(tick, reason)
                fill = {"symbol": p["symbol"], "ts": tick.ts, "kind": "close",
                        "side": pos.side, "qty": pos.qty, "price": entry,
                        "reason": reason,
                        "pnl": self.acct.ledger[-1]["pnl"] if self.acct.ledger else 0.0}
                self.fills.append(fill)
                self.emit(TOPIC_FILL, fill, ts=float(tick.ts),
                          correlation_id=msg.correlation_id)
        # 3) mark + publish equity (SURVIVOR's input).
        equity = self.acct.mark(tick)
        self.emit(TOPIC_EQUITY, {"symbol": p["symbol"], "ts": tick.ts,
                                 "equity": equity, "peak": self.acct.peak,
                                 "cash": self.acct.cash,
                                 "has_position": self.acct.pos is not None},
                  ts=float(tick.ts), correlation_id=msg.correlation_id)
