"""Stage 5 — EVALUATOR agent (Part 5).

The evaluation layer, separate from detection: consumes HUNTER
candidates (``opportunity.candidate``) plus the PREDICTOR consensus,
LIQUIDITY state, MEMORY recall and the QUANT monitor, and emits one
``opportunity.evaluated`` per candidate via ``core/agents/evaluation.py``
(``Evaluator`` — the pure, unit-tested logic; this agent is the bus
wiring around it).

The evaluated payload carries the calibrated directional probability
(from the consensus, never the raw detection score), expected return,
measured-history excursions (or ``insufficient_history``), execution
costs, risk/reward and model uncertainty. ARBITER consumes it and
re-decides when an evaluation lands on a tick it already has a
consensus for.

Outcomes are resolved from later snapshot mids only (``OutcomeStore``):
every resolved record also feeds the Platt recalibrator with the raw
consensus probability stored at candidate time — the calibration path
of Stage 3, applied to candidates.
"""
from __future__ import annotations

import json
import logging

from ..config import Config
from .base import Agent
from .evaluation import Evaluator
from .messages import (TOPIC_CONSENSUS, TOPIC_EVALUATED, TOPIC_LIQUIDITY,
                       TOPIC_MEMORY, TOPIC_MONITOR, TOPIC_OPPORTUNITY,
                       TOPIC_REGIME, TOPIC_SNAPSHOT)

log = logging.getLogger("predator.agents.evaluator")

EVALUATOR_STATE_VERSION = 1


def evaluator_state_name(name: str) -> str:
    return f"core_evaluator_{name}"


class EvaluatorAgent(Agent):
    name = "evaluator"
    topics = (TOPIC_OPPORTUNITY, TOPIC_CONSENSUS, TOPIC_LIQUIDITY,
              TOPIC_MEMORY, TOPIC_MONITOR, TOPIC_REGIME, TOPIC_SNAPSHOT)

    def __init__(self, bus=None, cfg: Config | None = None,
                 timeout_s: float = 5.0, store=None, name: str = "default",
                 **evaluator_kwargs):
        super().__init__(bus, timeout_s=timeout_s)
        self.cfg = cfg or Config()
        self.store = store
        self.state_name = evaluator_state_name(name)
        self.evaluator = Evaluator(cfg=cfg, **evaluator_kwargs)
        self._consensus: dict | None = None
        self._liquidity: dict | None = None
        self._memory: dict | None = None
        self._monitor: dict | None = None
        self._regime: tuple | None = None
        self._last_book: dict | None = None
        self.evaluations: list[dict] = []
        if store is not None:
            self._load()

    # ------------------------------------------------------------ persistence (Stage 8)
    def save(self, run_id: str = "") -> None:
        if self.store is None:
            return
        self.store.save_state(self.state_name, EVALUATOR_STATE_VERSION,
                              json.dumps(self.evaluator.state_dict()), run_id)

    def _load(self) -> None:
        rec = self.store.load_state(self.state_name,
                                    expected_version=EVALUATOR_STATE_VERSION)
        if rec is None:
            return
        try:
            d = rec.payload_json()
            if d.get("version") != EVALUATOR_STATE_VERSION:
                return
            self.evaluator = Evaluator.from_state(d, cfg=self.cfg)
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            log.warning("evaluator: stored payload unusable (%s); starting fresh", e)

    async def stop(self) -> None:
        self.save()
        await super().stop()

    async def on_message(self, msg) -> None:
        p = msg.payload
        if msg.topic == TOPIC_CONSENSUS:
            self._consensus = p
        elif msg.topic == TOPIC_LIQUIDITY:
            self._liquidity = p
        elif msg.topic == TOPIC_MEMORY:
            self._memory = p
        elif msg.topic == TOPIC_MONITOR:
            self._monitor = p
        elif msg.topic == TOPIC_REGIME:
            reg = p.get("regime") or ["UNKNOWN", 0.0]
            self._regime = (str(reg[0]), float(reg[1]))
        elif msg.topic == TOPIC_SNAPSHOT:
            self._last_book = {"bids": p["bids"], "asks": p["asks"],
                               "mid": p["mid"]}
            self.last_tick_ts = float(p["ts"])
            # Resolve pending outcomes from this later price, and feed
            # each resolved record to the Platt recalibrator.
            for rec in self.evaluator.outcomes.update(p["symbol"], float(p["ts"]),
                                                      float(p["mid"])):
                if rec.get("p") is not None:
                    self.evaluator.record_outcome(rec["p"], rec["y_direction"])
            return
        elif msg.topic == TOPIC_OPPORTUNITY:
            self.last_tick_ts = float(p["ts"])
            ev = self.evaluator.evaluate(
                p, consensus=self._consensus, liquidity=self._liquidity,
                book=self._last_book, memory=self._memory,
                monitor=self._monitor, regime=self._regime)
            self.evaluations.append(ev)
            self.emit(TOPIC_EVALUATED, ev, ts=float(p["ts"]),
                      correlation_id=msg.correlation_id)

    def calibration_report(self) -> dict:
        return self.evaluator.calibration_report()

    def history_summary(self) -> dict:
        return self.evaluator.outcomes.summary()
