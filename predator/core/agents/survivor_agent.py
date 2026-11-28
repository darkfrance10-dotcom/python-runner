"""Stage 6 — SURVIVOR agent (Part 4 / Part 8).

Independent risk-control engine with ABSOLUTE veto. Wraps ``core/survivor.py``
``Survivor`` (risk-per-trade, leverage cap, daily loss, latched max-drawdown
halt, ``new_day``) extended in Stage 6 with the full Part 8 enforcement
set: position sizing (risk -> size, capped by leverage / per-symbol /
total / correlation-adjusted exposure), exposure limits, correlation
exposure (conservative assumed 0.85 default until measured correlations
exist), emergency halt triggers (drawdown, daily loss, feed outage,
repeated errors, manual halt) and the typed manual halt/resume interface
(``risk.control`` messages — Telegram /shutdown + /resume arrive here in
Stage 12). Every order/decision passes through this agent's check; it is
the ONLY agent that can emit ``order.approved``, and no agent — including
ARBITER — can override or bypass it (EXECUTION only accepts
``order.approved`` messages carrying ``survivor_approved: True``).

PERSISTENCE (audit F-02, extended to v2 in Stage 6): ALL risk state —
equity, peak, day-start, halted flag + reason, positions, error count,
correlation matrix + source, halt/resume history — is saved to the Stage 1
state store (``core_survivor_<name>``, version 2) on every halt/resume
transition, every fill and on ``save()`` (periodic / shutdown), and
restored by ``load_survivor`` at construction. A restart mid-drawdown
resumes with the SAME budgets and the SAME halt: a bot that lost 9.9%
cannot restart into a fresh 10% drawdown budget, and a halted bot cannot
restart un-halted. A v1 row loads with the base fields and defaults for
the new ones; a corrupt/missing row starts fresh with a warning, never
a crash (same discipline as ``core/persistence.py``).

UN-HALT PATH (audit F-07): manual resume ONLY — never automatic. A resume
re-anchors the peak and the day-start to the current equity and is a
typed, logged event (``halt_history`` + a ``risk.halt`` message with
``halted: False``). The daily-loss halt alone still clears at the day
boundary (``new_day``); every other halt needs the manual resume.

Equity tracking: the agent marks equity from EXECUTION's ``account.equity``
messages and from its own approved fills; between fills the peak is the
max equity seen. Positions are tracked from ``order.fill`` messages.
Day rollover is on EVENT time (tick ts // 86400) — the v0 wall-clock bug
(audit F-06) is not repeated here. Feed outage is read from RADAR's
``market.feed_health`` (staleness on event time, never wall clock).
"""
from __future__ import annotations

import json
import logging

from ..config import Config
from ..survivor import Survivor
from .base import Agent
from .messages import (TOPIC_APPROVED, TOPIC_DECISION, TOPIC_EQUITY,
                       TOPIC_FEED_HEALTH, TOPIC_FILL, TOPIC_RISK_CONTROL,
                       TOPIC_RISK_HALT, TOPIC_SNAPSHOT, TOPIC_VETO)

log = logging.getLogger("predator.agents.survivor")

STATE_VERSION = 2


def survivor_state_name(name: str) -> str:
    return f"core_survivor_{name}"


class SurvivorAgent(Agent):
    name = "survivor"
    topics = (TOPIC_DECISION, TOPIC_EQUITY, TOPIC_SNAPSHOT, TOPIC_FEED_HEALTH,
              TOPIC_FILL, TOPIC_RISK_CONTROL)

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
        # Stage 9 — loss-learning size guardrail: the LOSS agent (wired
        # by build_system) reports the sizing multiplier after a loss
        # streak. It is identically 1.0 (losses never raise size) and
        # check_order enforces 0 < m <= 1; None means "no loss agent".
        self.loss_source = None
        # Stage 12 — prop-firm adapter (Part 13, wired by the runtime
        # only when a config file is provided; None = disabled). It sits
        # AFTER SURVIVOR in _on_decision: an order is approved only when
        # BOTH approve; a SURVIVOR veto is passed through verbatim and
        # the adapter never unblocks it. The adapter never sizes,
        # places, or closes an order — it gates NEW positions only.
        self.propfirm = None
        if store is not None:
            self._load()

    # ------------------------------------------------------------ persistence
    def state_dict(self) -> dict:
        d = {"version": STATE_VERSION, "equity": self.equity,
             "peak": self.peak, "day_start": self.sv.day_start,
             "halted": self.sv.halted, "reason": self.sv.reason,
             # The event-time day of the last snapshot seen: without it a
             # relay that crosses a day boundary silently swallows the
             # day rollover (a daily-loss halt would stay latched into
             # the new day instead of clearing at the boundary).
             "day": self._day}
        d.update(self.sv.risk_state_dict())
        d["equity"] = self.equity  # agent equity is authoritative
        return d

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
            version = d.get("version", 1)
            if version not in (1, STATE_VERSION):
                log.warning("survivor: stored version %s, expected %s; ignoring",
                            version, STATE_VERSION)
                return
            self.equity = float(d["equity"])
            self.peak = float(d["peak"])
            self.sv.day_start = float(d["day_start"])
            self.sv.halted = bool(d["halted"])
            self.sv.reason = str(d["reason"])
            self._day = d.get("day")
            self._was_halted = self.sv.halted
            if version == STATE_VERSION:
                # v2 fields: positions, error count, correlations, history.
                self.sv.restore_risk_state(d)
                self.equity = float(d.get("equity", self.equity))
                self.peak = float(d.get("peak", self.peak))
            else:
                log.warning("survivor: v1 risk state loaded; v2 fields "
                            "(positions, error count, correlations, history) "
                            "start at their defaults")
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            log.warning("survivor: stored payload unusable (%s); starting fresh", e)

    # ------------------------------------------------------------ halt plumbing
    def _emit_halt_transition(self, ts: float) -> None:
        """Emit risk.halt + persist on a halt-state transition. Guarded
        for the no-bus case (unit tests construct the agent standalone)."""
        if self.bus is None:
            return
        self.emit(TOPIC_RISK_HALT,
                  {"halted": self.sv.halted, "reason": self.sv.reason,
                   "equity": self.equity, "peak": self.peak},
                  ts=ts)
        self.save()

    def _check_halt_transition(self, ts: float) -> None:
        if self.sv.halted != self._was_halted:
            self._was_halted = self.sv.halted
            self._emit_halt_transition(ts)

    # ------------------------------------------------------------ inputs
    def update_equity(self, equity: float, ts: float = 0.0) -> None:
        """Test/maintenance entry point: set the marked equity (the live
        path gets it from EXECUTION's account.equity messages). Runs the
        halt check eagerly so a drawdown trips the halt even when no
        decision is pending."""
        self.equity = float(equity)
        self.peak = max(self.peak, self.equity)
        self.sv.check(self.equity, self.peak)
        self._check_halt_transition(ts=ts)

    def record_error(self, source: str = "unknown", ts: float = 0.0) -> dict | None:
        """Count a consecutive error; halts at the configured threshold
        (emergency halt: repeated errors). Returns the halt event, if any."""
        ev = self.sv.note_error(source)
        if ev is not None:
            self._check_halt_transition(ts=ts)
        return ev

    def record_ok(self) -> None:
        self.sv.note_ok()

    def manual_halt(self, reason: str, actor: str = "operator",
                    ts: float = 0.0) -> dict:
        """Typed manual halt (Telegram /shutdown in Stage 12). Latching;
        only a manual resume clears it."""
        ev = self.sv.halt(f"manual halt: {reason}", actor=actor,
                          equity=self.equity)
        self._check_halt_transition(ts=ts)
        return ev

    def manual_resume(self, actor: str = "operator",
                      ts: float = 0.0) -> dict | None:
        """THE un-halt path: manual resume only. Returns the typed resume
        event, or None when not halted. Re-anchors the peak to the current
        equity (the pure Survivor re-anchors the day-start)."""
        if not self.sv.halted:
            return None
        ev = self.sv.manual_resume(actor=actor, equity=self.equity)
        self.peak = self.equity
        self._was_halted = False
        self._emit_halt_transition(ts=ts)
        return ev

    @property
    def risk_events(self) -> list[dict]:
        """Typed, logged halt/resume history (audit trail)."""
        return list(self.sv.halt_history)

    async def on_message(self, msg) -> None:
        p = msg.payload
        if msg.topic == TOPIC_SNAPSHOT:
            day = int(float(p["ts"]) // 86400)
            if self._day is None:
                self._day = day
            elif day != self._day:
                self._day = day
                was_halted = self.sv.halted
                self.sv.new_day(self.equity)
                if was_halted and not self.sv.halted:
                    self._was_halted = False
                    self.emit(TOPIC_RISK_HALT,
                              {"halted": False, "reason": "",
                               "note": "daily-loss halt cleared at day boundary"},
                              ts=float(p["ts"]))
                    self._was_halted = False
                    self.save()
            self.last_tick_ts = float(p["ts"])
            return
        if msg.topic == TOPIC_EQUITY:
            self.update_equity(float(p["equity"]), ts=float(p.get("ts", 0.0)))
            self.peak = max(self.peak, float(p.get("peak", self.equity)))
            # Stage 12 — prop-firm adapter sees the same equity stream
            # (its drawdown breaches are detected here, eagerly, not
            # only when an order is attempted — like SURVIVOR's halt).
            if self.propfirm is not None:
                new_breaches = self.propfirm.update_equity(
                    float(p["equity"]), ts=float(p.get("ts", 0.0)))
                for b in new_breaches:
                    log.warning("prop-firm breach latched: %s (%s)",
                                b["rule"], b["detail"])
            return
        if msg.topic == TOPIC_FEED_HEALTH:
            for _sym, feed in (p.get("feeds") or {}).items():
                ev = self.sv.note_feed(bool(feed.get("data_ok", True)),
                                      float(feed.get("staleness_s", 0.0)))
                if ev is not None:
                    self._check_halt_transition(ts=float(p.get("ts", 0.0)))
                    break
            return
        if msg.topic == TOPIC_FILL:
            self.sv.on_fill(str(p.get("symbol", "BTCUSDT")),
                            int(p.get("side", 0)), float(p.get("qty", 0.0)),
                            float(p.get("price", 0.0)),
                            kind=str(p.get("kind", "open")))
            # Stage 12 — prop-firm adapter tracks the same fills (open
            # notionals for the position limits, closes + realized PnL
            # for trading-days / consistency).
            if self.propfirm is not None:
                self.propfirm.note_fill(
                    str(p.get("symbol", "BTCUSDT")),
                    int(p.get("side", 0)), float(p.get("qty", 0.0)),
                    float(p.get("price", 0.0)),
                    kind=str(p.get("kind", "open")),
                    ts=float(p.get("ts", 0.0)))
                if str(p.get("kind", "")) == "close" and p.get("pnl") is not None:
                    self.propfirm.note_close_pnl(
                        float(p.get("ts", 0.0)), float(p["pnl"]))
            self.save()
            return
        if msg.topic == TOPIC_RISK_CONTROL:
            command = str(p.get("command", "")).lower()
            actor = str(p.get("actor", "operator"))
            if command == "halt":
                self.manual_halt(str(p.get("reason", "manual halt")),
                                 actor=actor, ts=float(msg.ts))
            elif command == "resume":
                self.manual_resume(actor=actor, ts=float(msg.ts))
            else:
                log.warning("survivor: unknown risk.control command %r", command)
            return
        if msg.topic == TOPIC_DECISION:
            await self._on_decision(msg)

    async def _on_decision(self, msg) -> None:
        p = msg.payload
        ts = float(p["ts"])
        if p["action"] not in ("BUY", "SELL"):
            return  # WAIT / REJECT need no risk check and emit nothing
        side = 1 if p["action"] == "BUY" else -1
        price = float(p.get("price_ref") or 0.0)
        sl_bps = float(p.get("sl_bps") or 25.0)
        intended = p.get("intended_size")
        # Stage 9 — loss-streak size multiplier (identically 1.0:
        # losses never raise size; check_order enforces the bound).
        mult = 1.0
        if self.loss_source is not None:
            mult = float(self.loss_source.size_multiplier())
        result = self.sv.check_order(
            self.equity, self.peak, price, str(p.get("symbol", "BTCUSDT")),
            sl_bps=sl_bps,
            intended_qty=(float(intended) if intended else None),
            loss_multiplier=mult)
        if not result["approved"]:
            reason = result["veto_reason"] or "risk check failed"
            self.emit(TOPIC_VETO, {"symbol": p.get("symbol", "BTCUSDT"),
                                   "ts": ts, "action": p["action"],
                                   "reason": reason, "equity": self.equity,
                                   "peak": self.peak,
                                   "veto_details": result["reasons"]},
                      ts=ts, correlation_id=msg.correlation_id)
            self._check_halt_transition(ts=ts)
            return
        # Stage 12 — prop-firm gate AFTER SURVIVOR (Part 13 wiring).
        # An order is approved only when BOTH approve. A SURVIVOR veto
        # above is passed through verbatim (this code never runs then);
        # an adapter veto here emits the same TOPIC_VETO the engine
        # already handles — EXECUTION never sees an order.approved.
        if self.propfirm is not None:
            pf = self.propfirm.check_order(
                result, str(p.get("symbol", "BTCUSDT")),
                float(result["qty"]) * price, ts, equity=self.equity)
            if not pf["approved"]:
                reason = pf["veto_reason"] or "prop-firm rules"
                self.emit(TOPIC_VETO, {"symbol": p.get("symbol", "BTCUSDT"),
                                       "ts": ts, "action": p["action"],
                                       "reason": f"prop-firm: {reason}",
                                       "equity": self.equity,
                                       "peak": self.peak,
                                       "veto_details": pf["reasons"]},
                          ts=ts, correlation_id=msg.correlation_id)
                self._check_halt_transition(ts=ts)
                return
        qty = result["qty"]
        stop_dist = abs(price * sl_bps / 1e4) if price else 0.0
        self.emit(TOPIC_APPROVED, {
            "symbol": p.get("symbol", "BTCUSDT"), "ts": ts,
            "action": p["action"], "side": side, "qty": qty,
            "price_ref": price, "stop_dist": stop_dist,
            "survivor_approved": True, "decision_id": msg.message_id,
            "reasons": p.get("reasons", []),
            "caps_applied": result["caps_applied"]},
            ts=ts, correlation_id=msg.correlation_id)
