"""Stage 9 — LOSS agent (Part 11, learning from losses).

The 13th agent. It does NOT trade and does NOT size orders. It watches
the paper lifecycle and turns every realized losing trade into a
structured ``LossAnalysis`` (``core/loss_analysis.py`` — the pure
logic; this agent is the bus wiring around it, the same split as
EVALUATOR / ``evaluation.py``).

Subscriptions:
- ``market.snapshot`` — latest book/flow features (entry OOD check) +
  event-time day (day rollover for the daily report).
- ``prediction.forecast`` — per-horizon forecasts incl. supporting
  evidence (misleading-signal check, calibration state at entry).
- ``prediction.consensus`` — chosen horizon + stated p_up.
- ``decision`` — the ARBITER decision that actually caused the order:
  chosen horizon, p_up and the evaluation it was based on. This is
  the attribution source for "which prediction failed" — the consensus
  alone is not enough, because PREDICTOR re-emits a consensus every
  tick and a later one can overwrite the one the trade was decided on.
- ``opportunity.evaluated`` — detector type, p_direction, execution
  cost model at entry (expected slippage), memory base rate.
- ``regime.state`` — regime at entry / at exit.
- ``quant.monitor`` — per-head skill / trust at entry.
- ``order.fill`` — open fills (capture the entry context) and close
  fills (realized pnl -> analysis). One position per symbol, so a
  close is matched to its open by symbol, not by order id (the
  agent-built close fill carries no order id).
- ``account.equity`` — cumulative funding paid (funding during a trade
  = delta between open and close).

LIVE effects (deliberately narrow):
- Demotion feedback: when ``LossMonitor`` names a head whose realized
  loss rate persistently exceeds its stated probability, the agent
  emits ``quant.loss_feedback``; QUANT applies the demotion through
  the EXISTING ``CalibrationMonitor.demote()`` path (same status
  field, same events list as the skill demotion — never a silent
  mechanism). Feedback is sent once per head until the head leaves
  the candidate list (re-promotion is the existing skill-based path).
- Safe calibration offsets: computed per matured outcome by
  ``SafeUpdater`` (bounded, drift-guarded, logged) and persisted +
  reported — NOT injected into the live heads in this stage.
- Sizing: ``size_multiplier()`` is identically 1.0 (losses never
  raise size); SURVIVOR reads it through the ``loss_source`` wiring
  in ``build_system`` and ``Survivor.check_order`` enforces
  ``0 < multiplier <= 1``.

Reporting: at each event-time day rollover the agent emits
``loss.daily_report`` for the day just closed; ``daily_report(day)``
builds one on demand (the shape Stage 12 renders via
``render_text``). State (analyses, aggregates, offsets, actions)
persists via the state store as ``core_loss_<name>`` v1 — a relay
keeps every loss record (proven by the Stage 9 relay test).

No live order-placement code, no network, no wall clock in any
decision (event-time ts only).
"""
from __future__ import annotations

import json
import logging

from ..execution import walk_book
from ..loss_analysis import (LossAnalysis, LossAnalyzer, LossMonitor,
                             build_daily_report, event_day,
                             features_from_snapshot)
from .base import Agent
from .messages import (TOPIC_CONSENSUS, TOPIC_DECISION, TOPIC_EQUITY,
                       TOPIC_EVALUATED, TOPIC_FILL, TOPIC_FORECAST,
                       TOPIC_LOSS_FEEDBACK, TOPIC_LOSS_REPORT,
                       TOPIC_MONITOR, TOPIC_REGIME, TOPIC_SNAPSHOT)

log = logging.getLogger("predator.agents.loss")

LOSS_STATE_VERSION = 1


def loss_state_name(name: str) -> str:
    return f"core_loss_{name}"


def _jsonable(value):
    """Recursively convert tuples to lists (and nested dicts/lists)
    so a captured context is already in its persisted (JSON) form:
    a live record and the same record reloaded after a relay compare
    equal instead of differing on tuple-vs-list (the monitor summary's
    ``skill_by_regime`` values are tuples in memory, lists on disk)."""
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


class LossAgent(Agent):
    name = "loss"
    topics = (TOPIC_SNAPSHOT, TOPIC_FORECAST, TOPIC_CONSENSUS,
              TOPIC_DECISION, TOPIC_EVALUATED, TOPIC_REGIME, TOPIC_MONITOR,
              TOPIC_FILL, TOPIC_EQUITY)

    def __init__(self, bus=None, timeout_s: float = 5.0, store=None,
                 name: str = "default",
                 data_provenance: str = "synthetic"):
        super().__init__(bus, timeout_s=timeout_s)
        self.store = store
        self.state_name = loss_state_name(name)
        self.analyzer = LossAnalyzer(data_provenance=data_provenance)
        self.monitor = LossMonitor()
        self.actions_by_day: dict[int, list[dict]] = {}
        self._feedback_sent: set[str] = set()  # heads already reported
        self._last_day: int | None = None
        self._open_by_symbol: dict[str, str] = {}  # symbol -> trade_id
        # Latest context, refreshed every tick / message.
        self._snapshot: dict | None = None
        self._prev_snapshot: dict | None = None  # decision-tick book (E1)
        self._forecasts: dict = {}
        self._consensus: dict | None = None
        self._decision: dict | None = None  # last BUY/SELL decision
        self._evaluation: dict | None = None
        self._regime: str = "UNKNOWN"
        self._monitor: dict | None = None
        self._funding_paid: float = 0.0
        if store is not None:
            self._load()

    # ------------------------------------------------------------ persistence (Stage 8 pattern)
    def state_dict(self) -> dict:
        return {"version": LOSS_STATE_VERSION,
                "analyzer": self.analyzer.state_dict(),
                "monitor": self.monitor.state_dict(),
                "actions_by_day": {str(k): list(v)
                                   for k, v in self.actions_by_day.items()},
                "feedback_sent": sorted(self._feedback_sent),
                "last_day": self._last_day,
                "open_by_symbol": dict(self._open_by_symbol)}

    def save(self, run_id: str = "") -> None:
        if self.store is None:
            return
        self.store.save_state(self.state_name, LOSS_STATE_VERSION,
                              json.dumps(self.state_dict()), run_id)

    def _load(self) -> None:
        rec = self.store.load_state(self.state_name,
                                    expected_version=LOSS_STATE_VERSION)
        if rec is None:
            return
        try:
            d = rec.payload_json()
            if d.get("version") != LOSS_STATE_VERSION:
                return
            if d.get("analyzer") is not None:
                self.analyzer = LossAnalyzer.from_state(d["analyzer"])
            if d.get("monitor") is not None:
                self.monitor = LossMonitor.from_state(d["monitor"])
            self.actions_by_day = {
                int(k): list(v)
                for k, v in (d.get("actions_by_day") or {}).items()}
            self._feedback_sent = set(d.get("feedback_sent") or [])
            self._last_day = d.get("last_day")
            self._open_by_symbol = dict(d.get("open_by_symbol") or {})
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            log.warning("loss: stored payload unusable (%s); starting fresh", e)

    async def stop(self) -> None:
        self.save()
        await super().stop()

    # ------------------------------------------------------------ public views
    def size_multiplier(self) -> float:
        """Sizing multiplier after the current loss streak: 1.0, always.
        SURVIVOR reads this through the build_system wiring."""
        return self.analyzer.size_multiplier()

    @property
    def analyses(self) -> list[LossAnalysis]:
        return list(self.analyzer.analyses)

    @property
    def consecutive_losses(self) -> int:
        return self.analyzer.consecutive_losses

    def _record_action(self, day: int, kind: str, detail: str) -> None:
        self.actions_by_day.setdefault(day, []).append(
            {"kind": kind, "detail": detail, "day": day})

    def daily_report(self, day: int) -> dict:
        """Build the typed daily report for ``day`` on demand (the
        shape Stage 12 renders). Trend points for the day are recorded
        first (idempotent — a second call records nothing twice)."""
        rows = [a for a in self.analyzer.analyses if a.day == day]
        self.monitor.record_trends(day, rows)
        return build_daily_report(
            day, rows, monitor=self.monitor,
            actions=self.actions_by_day.get(day, []),
            data_provenance=self.analyzer.data_provenance)

    def report_summary(self) -> dict:
        """Compact loss-learning view for the runtime report."""
        counts = {c: 0 for c in ("bad_prediction", "bad_execution",
                                 "regime_change", "normal_loss")}
        for a in self.analyzer.analyses:
            counts[a.primary_class] = counts.get(a.primary_class, 0) + 1
        return {
            "data_provenance": self.analyzer.data_provenance,
            "n_trades": self.analyzer.n_trades,
            "n_losses": self.analyzer.n_losses,
            "consecutive_losses": self.analyzer.consecutive_losses,
            "size_multiplier": self.size_multiplier(),
            "counts_by_class": counts,
            "worst_losses": [a.to_dict() for a in sorted(
                self.analyzer.analyses, key=lambda x: x.pnl)[:3]],
            "heads_exceeding_expectation":
                self.monitor.heads_exceeding_expectation(),
            "detectors_exceeding_expectation":
                self.monitor.detectors_exceeding_expectation(),
            "overconfidence_trend": self.monitor.overconfidence_trend(),
            "calibration_offsets": dict(self.analyzer.updater.offsets),
            "damped_updates": list(self.analyzer.updater.events),
            "current_day_report": (
                self.daily_report(self._last_day)
                if self._last_day is not None else None),
        }

    # ------------------------------------------------------------ entry context
    def _entry_context(self, fill: dict) -> dict:
        """Assemble the entry context from the latest known state. Every
        field is a snapshot of what was known AT ENTRY — later messages
        never rewrite it. The ARBITER decision is the attribution
        source (head, p, evaluation); the consensus / evaluation
        payloads are fallbacks."""
        symbol = str(fill.get("symbol", "BTCUSDT"))
        side = int(fill.get("side", 0))
        qty = float(fill.get("filled_qty") or fill.get("qty") or 0.0)
        requested = float(fill.get("requested_qty") or qty)
        decision = self._decision or {}
        if decision.get("symbol") != symbol:
            decision = {}
        consensus = self._consensus or {}
        evaluation = decision.get("evaluation") or self._evaluation or {}
        head = str(decision.get("chosen_horizon")
                   or consensus.get("chosen_horizon") or "unknown")
        p_direction = evaluation.get("p_direction")
        if p_direction is None:
            p_up = decision.get("p_up", consensus.get("p_up"))
            if p_up is not None:
                p_direction = float(p_up) if side > 0 else 1.0 - float(p_up)
        calibration_state: dict = {}
        monitor = self._monitor or {}
        heads = monitor.get("heads") or {}
        if head in heads:
            calibration_state = _jsonable(
                dict((heads[head] or {}).get("monitor") or {}))
        expected_slip = self._expected_slippage(symbol, side, requested,
                                                evaluation)
        forecast = self._forecasts.get(head) or {}
        return {
            "trade_id": f"{symbol}:{fill.get('order_id', 'open')}",
            "symbol": symbol, "side": side,
            "open_ts": float(fill.get("ts", 0.0)),
            "entry_price": float(fill.get("avg_price")
                                 or fill.get("price") or 0.0),
            "qty": qty,
            "requested_qty": requested,
            "entry_slippage_bps": float(fill.get("slippage_bps") or 0.0),
            "expected_slippage_bps": expected_slip,
            "decision_ts": float(decision.get("ts") or consensus.get("ts")
                                 or fill.get("ts") or 0.0),
            "head": head, "p_stated": p_direction,
            "calibration_state": calibration_state,
            "regime_entry": self._regime,
            "features": features_from_snapshot(self._snapshot or {}),
            "evidence": list(forecast.get("supporting_evidence") or []),
            "detector_type": str(evaluation.get("detection_type") or "unknown"),
            "funding_paid_at_open": self._funding_paid,
        }

    def _expected_slippage(self, symbol: str, side: int, qty: float,
                           evaluation: dict) -> float:
        """Expected one-way entry slippage for the TRADED qty, from the
        decision-tick book (the book the decision was based on — the
        previous snapshot at open-fill time). Walking that book for the
        actual size is size-aware: the evaluator's cost model is sized
        for its own 0.1 qty and would call a 5.0-qty fill's 2.5 bps
        '5x expected' when it is exactly what the decision book
        promised. Falls back to the evaluation's cost model, then to
        the 2.0 bps default."""
        prev = self._prev_snapshot
        if prev is not None and str(prev.get("symbol", symbol)) == symbol:
            mid = float(prev.get("mid") or 0.0)
            levels = prev.get("asks") if side > 0 else prev.get("bids")
            if levels and mid > 0 and qty > 0:
                filled, px = walk_book(
                    [(float(p_), float(q_)) for p_, q_ in levels], qty)
                if filled > 0:
                    return max(0.5, abs(px - mid) / mid * 1e4)
        cost_detail = evaluation.get("cost_detail") or {}
        if cost_detail.get("slippage_bps") is not None:
            # cost_detail slippage is round-trip (2x one-way).
            return max(0.5, float(cost_detail["slippage_bps"]) / 2.0)
        return 2.0

    # ------------------------------------------------------------ messages
    async def on_message(self, msg) -> None:
        p = msg.payload
        if msg.topic == TOPIC_SNAPSHOT:
            self._prev_snapshot = self._snapshot
            self._snapshot = dict(p)
            self.last_tick_ts = float(p["ts"])
            day = event_day(float(p["ts"]))
            if self._last_day is None:
                self._last_day = day
            elif day != self._last_day:
                prev = self._last_day
                self._last_day = day
                rows = [a for a in self.analyzer.analyses if a.day == prev]
                self.monitor.record_trends(prev, rows)
                if self.bus is not None:
                    self.emit(TOPIC_LOSS_REPORT,
                              self.daily_report(prev), ts=float(p["ts"]),
                              correlation_id=msg.correlation_id)
            return
        if msg.topic == TOPIC_FORECAST:
            horizon = str(p.get("horizon") or "")
            if horizon:
                self._forecasts[horizon] = dict(p)
            return
        if msg.topic == TOPIC_CONSENSUS:
            self._consensus = dict(p)
            return
        if msg.topic == TOPIC_DECISION:
            # Only BUY/SELL decisions cause orders; WAIT/REJECT carry
            # no trade attribution.
            if p.get("action") in ("BUY", "SELL"):
                self._decision = dict(p)
            return
        if msg.topic == TOPIC_EVALUATED:
            self._evaluation = dict(p)
            return
        if msg.topic == TOPIC_REGIME:
            reg = p.get("regime") or ["UNKNOWN", 0.0]
            self._regime = str(reg[0])
            return
        if msg.topic == TOPIC_MONITOR:
            self._monitor = dict(p)
            return
        if msg.topic == TOPIC_EQUITY:
            self._funding_paid = float(p.get("funding_paid") or 0.0)
            return
        if msg.topic != TOPIC_FILL:
            return
        kind = str(p.get("kind", ""))
        symbol = str(p.get("symbol", "BTCUSDT"))
        if kind == "open":
            ctx = self._entry_context(p)
            self.analyzer.note_open(ctx)
            self._open_by_symbol[symbol] = ctx["trade_id"]
            return
        if kind != "close":
            return  # WORKING / CANCELLED / order records are not trades
        trade_id = self._open_by_symbol.pop(symbol, None)
        if trade_id is None:
            return  # no entry context (e.g. position predates this agent)
        pnl = p.get("pnl")
        if pnl is None:
            return  # without a realized pnl there is nothing to learn from
        # Capture the entry context BEFORE note_close pops it: winners
        # produce no analysis, but their outcome still belongs to the
        # head / regime / detector that opened them.
        entry = self.analyzer.open_trades.get(trade_id) or {}
        close = {"close_ts": float(p.get("ts", 0.0)),
                 "exit_price": float(p.get("avg_price")
                                     or p.get("price") or 0.0),
                 "pnl": float(pnl), "reason": str(p.get("reason") or ""),
                 "exit_slippage_bps": float(p.get("slippage_bps") or 0.0),
                 "regime_exit": self._regime,
                 "funding_paid": self._funding_paid}
        analysis = self.analyzer.note_close(trade_id, close)
        # Every closed trade (win or loss) feeds the monitor's rate
        # tables exactly once; only losses produce an analysis record.
        self.monitor.ingest_outcome(
            head=str(entry.get("head") or "unknown"),
            regime=str(entry.get("regime_entry") or "UNKNOWN"),
            detector=str(entry.get("detector_type") or "unknown"),
            p_stated=entry.get("p_stated"),
            won=(float(pnl) >= 0))
        if analysis is None:
            self.save()
            return
        self.monitor.ingest(analysis)
        day = analysis.day
        # Damped / drift-guarded updates are already logged by the
        # updater at note_close time; surface them as day actions
        # (once per event — never re-recorded on a later loss).
        for ev in self.analyzer.updater.events:
            if ev.get("ts") != analysis.close_ts or not ev.get("damped"):
                continue
            detail = (f"head {ev['head']}: proposed {ev['proposed']:+.4f} "
                      f"damped to {ev['applied']:+.4f}"
                      + (" (DRIFT GUARD tripped)" if ev.get("drift_tripped") else ""))
            if any(a.get("detail") == detail
                   for a in self.actions_by_day.get(day, [])):
                continue
            self._record_action(day, "damped_update", detail)
        # Demotion feedback (existing monitor path, via QUANT).
        for cand in self.monitor.demotion_candidates():
            if cand["head"] in self._feedback_sent:
                continue
            self._feedback_sent.add(cand["head"])
            self._record_action(day, "loss_feedback_sent",
                                f"head {cand['head']}: {cand['reason']}")
            if self.bus is not None:
                self.emit(TOPIC_LOSS_FEEDBACK,
                          {"head": cand["head"],
                           "loss_rate": cand["loss_rate"],
                           "expected_loss_rate": cand["expected_loss_rate"],
                           "excess": cand["excess"], "n": cand["n"],
                           "reason": cand["reason"],
                           "symbol": symbol, "ts": float(p.get("ts", 0.0))},
                          ts=float(p.get("ts", 0.0)),
                          correlation_id=msg.correlation_id)
        self.save()
