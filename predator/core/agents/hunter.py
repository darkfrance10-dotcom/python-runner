"""Stage 5 — HUNTER agent (Part 4 / Part 5).

Broad opportunity discovery: consumes RADAR snapshots + FLOW metrics +
LIQUIDITY state + QUANT forecasts + regime state, emits typed candidate
opportunities on ``opportunity.candidate`` — with a detection type + raw
score, NOT a trading decision (the decision is ARBITER's job).

The detection logic lives in ``core/agents/detectors.py``
(``DetectorEngine`` — the full Part 5 taxonomy: 14 detection types,
each with a stated definition, thresholds and inputs, and an explicit
unavailable state when its inputs have never been seen). This agent is
the bus wiring around it; ``detector_status(symbol)`` reports per-type
availability.

``raw_score`` is a 0–1 strength measure of the detection, NOT a
probability of success (Part 5: high model score != high probability of
success — calibration of candidates is the EVALUATOR's job, Stage 5b).
A candidate carries ``direction_hint`` ("UP"/"DOWN") and the raw
features behind it, so ARBITER can weigh it without re-deriving
anything.
"""
from __future__ import annotations

from .base import Agent
from .detectors import DETECTION_TYPES, DetectorEngine
from .messages import (TOPIC_FLOW, TOPIC_FORECAST, TOPIC_LIQUIDITY,
                       TOPIC_MONITOR, TOPIC_OPPORTUNITY, TOPIC_REGIME,
                       TOPIC_SNAPSHOT)


class HunterAgent(Agent):
    name = "hunter"
    topics = (TOPIC_SNAPSHOT, TOPIC_FLOW, TOPIC_LIQUIDITY, TOPIC_FORECAST,
              TOPIC_REGIME, TOPIC_MONITOR)

    def __init__(self, bus=None, imb_threshold: float = 0.6,
                 accel_threshold: float = 0.5, min_depth: float = 1.0,
                 cooldown_ticks: int = 10, timeout_s: float = 5.0):
        super().__init__(bus, timeout_s=timeout_s)
        self.imb_threshold = imb_threshold
        self.accel_threshold = accel_threshold
        self.min_depth = min_depth
        self.engine = DetectorEngine(imb_threshold=imb_threshold,
                                     accel_threshold=accel_threshold,
                                     min_depth=min_depth,
                                     cooldown_ticks=cooldown_ticks)
        self.candidates: list[dict] = []

    def detector_status(self, symbol: str = "BTCUSDT") -> dict:
        """Per-detection-type availability (see detectors.py): detectors
        whose inputs have never been seen are listed as unavailable
        with the reason — never silently skipped."""
        return self.engine.status(symbol)

    @property
    def detection_types(self):
        return DETECTION_TYPES

    def _emit_detections(self, detections: list[dict], correlation_id: str) -> None:
        for d in detections:
            cand = {"symbol": d["symbol"], "ts": d["ts"],
                    "detection_type": d["detection_type"],
                    "raw_score": d["raw_score"],
                    "direction_hint": d["direction_hint"],
                    "features": d["features"]}
            self.candidates.append(cand)
            self.emit(TOPIC_OPPORTUNITY, cand, ts=float(d["ts"]),
                      correlation_id=correlation_id)

    async def on_message(self, msg) -> None:
        p = msg.payload
        self.last_tick_ts = float(p.get("ts", 0))
        if msg.topic == TOPIC_SNAPSHOT:
            self._emit_detections(self.engine.on_snapshot(p), msg.correlation_id)
        elif msg.topic == TOPIC_FLOW:
            self._emit_detections(self.engine.on_flow(p), msg.correlation_id)
        elif msg.topic == TOPIC_LIQUIDITY:
            self._emit_detections(self.engine.on_liquidity(p), msg.correlation_id)
        elif msg.topic == TOPIC_REGIME:
            self._emit_detections(self.engine.on_regime(p), msg.correlation_id)
        elif msg.topic == TOPIC_MONITOR:
            self.engine.on_monitor(p)
        # TOPIC_FORECAST is subscribed for future use (forecast-aware
        # detectors); no detector fires on a forecast alone.
