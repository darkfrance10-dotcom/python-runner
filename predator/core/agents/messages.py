"""Stage 4 — agent framework: typed messages (Part 4).

All inter-agent traffic goes through ``AgentMessage``: frozen dataclasses,
one topic vocabulary, JSON-able dict payloads, event-time timestamps and a
correlation id that ties a decision back to the snapshot / prediction /
opportunity that caused it. No shared mutable state between agents — the
only cross-agent state is the persisted state store (Stage 1) and the
messages on the bus.

Topic vocabulary (the full contract; an unknown topic is a bug, not a
warning — ``AgentMessage`` refuses it at construction):
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

# --- topic vocabulary -------------------------------------------------------
TOPIC_SNAPSHOT = "market.snapshot"        # RADAR -> all: tick + book + feed health
TOPIC_FEED_HEALTH = "market.feed_health"  # RADAR -> all: per-feed data_ok / staleness
TOPIC_OPPORTUNITY = "opportunity.candidate"  # HUNTER -> ARBITER / EVALUATOR
TOPIC_EVALUATED = "opportunity.evaluated"  # EVALUATOR -> ARBITER (Stage 5)
TOPIC_FLOW = "flow.metrics"               # FLOW -> HUNTER / QUANT
TOPIC_LIQUIDITY = "liquidity.state"       # LIQUIDITY -> HUNTER / ARBITER / EXECUTION
TOPIC_FORECAST = "prediction.forecast"    # QUANT -> PREDICTOR / HUNTER
TOPIC_CONSENSUS = "prediction.consensus"  # PREDICTOR -> ARBITER
TOPIC_MONITOR = "quant.monitor"           # QUANT -> all: per-head skill / trust
TOPIC_REGIME = "regime.state"             # QUANT -> ARBITER (HMM regime + fallback mode)
TOPIC_MACRO = "macro.events"              # MACRO -> ARBITER
TOPIC_MEMORY = "memory.recall"            # MEMORY -> ARBITER
TOPIC_DECISION = "decision"               # ARBITER -> SURVIVOR
TOPIC_APPROVED = "order.approved"         # SURVIVOR -> EXECUTION (only path to a fill)
TOPIC_VETO = "order.veto"                 # SURVIVOR -> all: a decision was blocked
TOPIC_FILL = "order.fill"                 # EXECUTION -> SURVIVOR / all
TOPIC_FUNDING = "market.funding"          # Stage 7: OKX funding rate ->
# EXECUTION (accrues funding on open perps positions). Payload:
# {"symbol", "rate" (float, or None = unavailable), "ts",
# "next_funding_ts"}. A missing rate is recorded, never invented.
TOPIC_EQUITY = "account.equity"           # EXECUTION -> SURVIVOR / all
TOPIC_RISK_HALT = "risk.halt"             # SURVIVOR -> all: trading halted / resumed
TOPIC_RISK_CONTROL = "risk.control"       # operator -> SURVIVOR: {"command": "halt"|"resume", "actor": ..., "reason": ...} (Stage 6: typed manual halt/resume; Telegram /shutdown + /resume arrive here in Stage 12)
TOPIC_CLOSE_ALL = "order.close_all"        # Stage 12: operator -> EXECUTION: {"actor": ..., "reason": ...} — close the open position (if any) + cancel the working order on the NEXT market tick, through the normal execution close path (same acct.close + order.fill as a stop/target close). A close is risk-reducing, not a new position, so it needs no SURVIVOR approval; /closeall first publishes a risk.control halt so no new entry can open meanwhile. Telegram is the only sender.
TOPIC_LOSS_FEEDBACK = "quant.loss_feedback"  # Stage 9: LOSS -> QUANT: a head whose realized loss rate persistently exceeds its stated probability, with the evidence (n, loss rate, expected rate, excess). QUANT demotes through the existing CalibrationMonitor path; the LOSS agent never demotes anything itself.
TOPIC_LOSS_REPORT = "loss.daily_report"    # Stage 9: LOSS -> all: the typed per-day loss report (Stage 12 renders it in Telegram).

KNOWN_TOPICS = frozenset({
    TOPIC_SNAPSHOT, TOPIC_FEED_HEALTH, TOPIC_OPPORTUNITY, TOPIC_EVALUATED,
    TOPIC_FLOW, TOPIC_LIQUIDITY, TOPIC_FORECAST, TOPIC_CONSENSUS, TOPIC_MONITOR,
    TOPIC_REGIME, TOPIC_MACRO, TOPIC_MEMORY, TOPIC_DECISION, TOPIC_APPROVED,
    TOPIC_VETO, TOPIC_FILL, TOPIC_FUNDING, TOPIC_EQUITY, TOPIC_RISK_HALT, TOPIC_RISK_CONTROL,
    TOPIC_LOSS_FEEDBACK, TOPIC_LOSS_REPORT, TOPIC_CLOSE_ALL,
})


@dataclass(frozen=True)
class AgentMessage:
    """One typed bus message. Frozen: a message in flight cannot be mutated
    by a downstream agent, so a decision can always be traced back to the
    exact payload that caused it."""
    sender: str
    topic: str
    payload: dict = field(default_factory=dict)
    ts: float = 0.0                     # event time (tick ts), never wall clock
    correlation_id: str = ""            # ties decision -> snapshot/prediction
    message_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __post_init__(self):
        if not isinstance(self.sender, str) or not self.sender:
            raise ValueError("AgentMessage.sender must be a non-empty string")
        if self.topic not in KNOWN_TOPICS:
            raise ValueError(f"unknown topic {self.topic!r}")
        if not isinstance(self.payload, dict):
            raise ValueError("AgentMessage.payload must be a dict")
        if self.ts < 0:
            raise ValueError("AgentMessage.ts must be >= 0 (event time)")
        if not self.correlation_id:
            object.__setattr__(self, "correlation_id", self.message_id)

    def with_payload(self, **updates: Any) -> "AgentMessage":
        """A derived message (same correlation id, new payload fields)."""
        payload = dict(self.payload)
        payload.update(updates)
        return AgentMessage(sender=self.sender, topic=self.topic,
                            payload=payload, ts=self.ts,
                            correlation_id=self.correlation_id)


def new_message(sender: str, topic: str, payload: dict | None = None,
                ts: float = 0.0, correlation_id: str = "") -> AgentMessage:
    """Convenience constructor (ts defaults to wall clock only when the
    caller has no event time — agents on the tick path always pass ts)."""
    return AgentMessage(sender=sender, topic=topic, payload=dict(payload or {}),
                        ts=ts if ts else time.time(),
                        correlation_id=correlation_id)
