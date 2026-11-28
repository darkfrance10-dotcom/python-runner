"""Stage 4 — SURVIVOR agent (Part 4 / Part 8).

Independent risk-control engine with ABSOLUTE veto. Wraps ``core/survivor.py``
``Survivor`` (risk-per-trade, leverage cap, daily loss, latched max-drawdown
halt, ``new_day``). Every order/decision passes through this agent's check;
it is the ONLY agent that can emit ``order.approved``, and no agent —
including ARBITER — can override or bypass it (EXECUTION only accepts
``order.approved`` messages carrying ``survivor_approved: True``).

PERSISTENCE (closes audit F-02 on this path): the risk state — peak,
day-start equity, halted flag, halt reason, current equity — is saved to
the Stage 1 state store (``core_survivor_<name>``, version 1) on every
halt transition and on ``save()`` (periodic / shutdown), and restored by
``load_survivor`` at construction. A restart mid-drawdown resumes with
the SAME budgets: a bot that lost 9.9% cannot restart into a fresh 10%
drawdown budget. A corrupt/missing row starts fresh with a warning, never
a crash (same discipline as ``core/persistence.py``).

Equity tracking: the agent marks equity from EXECUTION's ``account.equity``
messages and from its own approved fills; between fills the peak is the
max equity seen. Day rollover is on EVENT time (tick ts // 86400) — the
v0 wall-clock bug (audit F-06) is not repeated here.
"""
from __future__ import annotations

import json
import logging

from ..config import Config
from ..survivor import Survivor
from .base import Agent
from .messages import (TOPIC_APPROVED, TOPIC_DECISION, TOPIC_EQUITY,
                       TOPIC_RISK_HALT, TOPIC_SNAPSHOT, TOPIC_VETO)

log = logging.getLogger("predator.agents.survivor")

STATE_VERSION = 1


def survivor_state_name(name: str) -> str:
    return f"core_survivor_{name}"


class SurvivorAgent(Agent):
    name = "survivor"
    topics = (TOPIC_DECISION, TOPIC_EQUITY, TOPIC_SNAPSHOT)

    def __init__(self, bus=None, cfg: Config | None = None,
                 store=None, name: str = "default", timeout_s: float = 5.0):
        super().__init__(bus, timeout_s=timeout_s)
        self.cfg = cfg or Config()
        self.store = store
        self.state_name = survivor_state_name(name)
        self.sv = Survivor(self.cfg)
        self.equity = self.cfg.initial_capital
        self.peak = self.cfg.initial_capital
        self._day: int | None = None
        self._was_halted = False
        if store is not None:
            self._load()

    # ------------------------------------------------------------ persistence
    def state_dict(self) -> dict:
        return {"version": STATE_VERSION, "equity": self.equity,
                "peak": self.peak, "day_start": self.sv.day_start,
                "halted": self.sv.halted, "reason": self.sv.reason}

    def save(self, run_id: str = "") -> None:
        if self.store is None:
            return
        self.store.save_state(self.state_name, STATE_VERSION,
                              json.dumps(self.state_dict()), run_id)

    def _load(self) -> None:
        rec = self.store.load_state(self.state_name,
                                    expected_version=STATE_VERSION)
        if rec is None:
            return
        try:
            d = rec.payload_json()
            if d.get("version") != STATE_VERSION:
                log.warning("survivor: stored version %s, expected %s; ignoring",
                            d.get("version"), STATE_VERSION)
                return
            self.equity = float(d["equity"])
            self.peak = float(d["peak"])
            self.sv.day_start = float(d["day_start"])
            self.sv.halted = bool(d["halted"])
            self.sv.reason = str(d["reason"])
            self._was_halted = self.sv.halted
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            log.warning("survivor: stored payload unusable (%s); starting fresh", e)

    # ------------------------------------------------------------ inputs
    def update_equity(self, equity: float) -> None:
        """Test/maintenance entry point: set the marked equity (the live
        path gets it from EXECUTION's account.equity messages)."""
        self.equity = float(equity)
        self.peak = max(self.peak, self.equity)

    async def on_message(self, msg) -> None:
        p = msg.payload
        if msg.topic == TOPIC_SNAPSHOT:
            day = int(float(p["ts"]) // 86400)
            if self._day is None:
                self._day = day
            elif day != self._day:
                self._day = day
                self.sv.new_day(self.equity)
                if not self.sv.halted and self._was_halted:
                    self.emit(TOPIC_RISK_HALT,
                              {"halted": False, "reason": "",
                               "note": "daily-loss halt cleared at day boundary"},
                              ts=float(p["ts"]))
                    self._was_halted = False
            self.last_tick_ts = float(p["ts"])
            return
        if msg.topic == TOPIC_EQUITY:
            self.update_equity(float(p["equity"]))
            self.peak = max(self.peak, float(p.get("peak", self.equity)))
            return
        if msg.topic == TOPIC_DECISION:
            await self._on_decision(msg)

    async def _on_decision(self, msg) -> None:
        p = msg.payload
        ts = float(p["ts"])
        if p["action"] not in ("BUY", "SELL"):
            return  # WAIT / REJECT need no risk check and emit nothing
        side = 1 if p["action"] == "BUY" else -1
        # The check: halted? daily loss? max drawdown? Then sizing.
        ok = self.sv.check(self.equity, self.peak)
        price = float(p.get("price_ref") or 0.0)
        stop_dist = abs(price * 25.0 / 1e4) if price else 0.0
        qty = 0.0
        if ok and price:
            qty = self.sv.size(self.equity, self.peak, price, stop_dist, False)
        if not ok or qty <= 0:
            reason = self.sv.reason or "risk check failed (qty 0)"
            self.emit(TOPIC_VETO, {"symbol": p.get("symbol", "BTCUSDT"),
                                   "ts": ts, "action": p["action"],
                                   "reason": reason, "equity": self.equity,
                                   "peak": self.peak},
                      ts=ts, correlation_id=msg.correlation_id)
            if self.sv.halted and not self._was_halted:
                self.emit(TOPIC_RISK_HALT,
                          {"halted": True, "reason": self.sv.reason,
                           "equity": self.equity, "peak": self.peak},
                          ts=ts, correlation_id=msg.correlation_id)
                self._was_halted = True
                self.save()
            return
        self.emit(TOPIC_APPROVED, {
            "symbol": p.get("symbol", "BTCUSDT"), "ts": ts,
            "action": p["action"], "side": side, "qty": qty,
            "price_ref": price, "stop_dist": stop_dist,
            "survivor_approved": True, "decision_id": msg.message_id,
            "reasons": p.get("reasons", [])},
            ts=ts, correlation_id=msg.correlation_id)
