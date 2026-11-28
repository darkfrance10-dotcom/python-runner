"""Stage 4 — HUNTER agent (Part 4).

Broad opportunity discovery: consumes RADAR snapshots + FLOW metrics +
LIQUIDITY state + QUANT forecasts, emits typed candidate opportunities on
``opportunity.candidate`` — with a detection type + raw score, NOT a
trading decision (the decision is ARBITER's job, Stage 6 scope).

Detection types shipped in this stage (the full Part 5 taxonomy is
Stage 5 work; these two prove the plumbing end to end):
1. ``liquidity_imbalance`` — top-of-book imbalance beyond ``imb_threshold``
   with enough depth on the heavy side (a one-sided book).
2. ``aggressive_flow_acceleration`` — Hawkes buy/sell intensity ratio
   accelerating beyond ``accel_threshold`` (a burst of aggressive flow).

``raw_score`` is a 0–1 strength measure of the detection, NOT a
probability of success (Part 5: high model score != high probability of
success — calibration of candidates is Stage 5/10 work). A candidate
carries ``direction_hint`` ("UP"/"DOWN") and the raw features behind it,
so ARBITER can weigh it without re-deriving anything.
"""
from __future__ import annotations

from .base import Agent
from .messages import (TOPIC_FLOW, TOPIC_FORECAST, TOPIC_LIQUIDITY,
                       TOPIC_OPPORTUNITY, TOPIC_SNAPSHOT)


class HunterAgent(Agent):
    name = "hunter"
    topics = (TOPIC_SNAPSHOT, TOPIC_FLOW, TOPIC_LIQUIDITY, TOPIC_FORECAST)

    def __init__(self, bus=None, imb_threshold: float = 0.6,
                 accel_threshold: float = 0.5, min_depth: float = 1.0, timeout_s: float = 5.0):
        super().__init__(bus, timeout_s=timeout_s)
        self.imb_threshold = imb_threshold
        self.accel_threshold = accel_threshold
        self.min_depth = min_depth
        self.candidates: list[dict] = []

    def _emit_candidate(self, detection_type: str, symbol: str, ts: float,
                        raw_score: float, direction_hint: str,
                        features: dict, correlation_id: str) -> None:
        cand = {"symbol": symbol, "ts": ts, "detection_type": detection_type,
                "raw_score": round(max(0.0, min(1.0, raw_score)), 4),
                "direction_hint": direction_hint, "features": features}
        self.candidates.append(cand)
        self.emit(TOPIC_OPPORTUNITY, cand, ts=float(ts),
                  correlation_id=correlation_id)

    async def on_message(self, msg) -> None:
        p = msg.payload
        symbol, ts = p["symbol"], float(p["ts"])
        self.last_tick_ts = ts
        if msg.topic == TOPIC_LIQUIDITY:
            imb = p["imbalance"]
            heavy = max(p["bid_depth"], p["ask_depth"])
            if abs(imb) >= self.imb_threshold and heavy >= self.min_depth:
                self._emit_candidate(
                    "liquidity_imbalance", symbol, ts,
                    raw_score=abs(imb),
                    direction_hint="UP" if imb > 0 else "DOWN",
                    features={"imbalance": imb, "bid_depth": p["bid_depth"],
                              "ask_depth": p["ask_depth"],
                              "spread_bps": p["spread_bps"]},
                    correlation_id=msg.correlation_id)
        elif msg.topic == TOPIC_FLOW:
            accel, ratio = p["acceleration"], p["hawkes_ratio"]
            if abs(accel) >= self.accel_threshold:
                self._emit_candidate(
                    "aggressive_flow_acceleration", symbol, ts,
                    raw_score=min(1.0, abs(accel)),
                    direction_hint="UP" if accel > 0 else "DOWN",
                    features={"hawkes_ratio": ratio, "acceleration": accel,
                              "ofi": p["ofi"], "flow_z": p["flow_z"]},
                    correlation_id=msg.correlation_id)
