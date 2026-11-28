"""Stage 4 — PREDICTOR agent (Part 4).

Probabilistic multi-horizon forecasts — selection, not modeling. QUANT
owns the engine; PREDICTOR consumes ``prediction.forecast`` (all horizons),
applies the Stage 3 gates, and emits ONE consolidated forecast per tick on
``prediction.consensus``:

- ``chosen_horizon``: the tradeable horizon with the strongest calibrated
  edge (|p_up − 0.5|), among heads whose ``status == "live"`` AND
  ``warmed_up`` (the ``tradeable()`` gate — a prediction object is data,
  not permission). No live head → consensus is ``observe_only`` with
  ``direction == "FLAT"`` and no chosen horizon.
- ``p_up`` / ``direction`` / ``confidence_interval`` / ``expected_move_bps``
  / ``uncertainty`` / ``model_disagreement``: copied from the chosen head's
  full prediction object.
- ``all_horizons``: the p_up of every head this tick (disagreement source).

Holm-Bonferroni across heads (``core/monitoring.py`` ``holm_trusted``) is
the QUANT monitor's job; PREDICTOR additionally refuses a consensus when
the chosen head's monitor status (in the forecast payload's ``status``)
is not live — belt and braces, the gate is checked in two places so a
stale forecast can never become a tradeable consensus.
"""
from __future__ import annotations

from .base import Agent
from .messages import TOPIC_CONSENSUS, TOPIC_FORECAST


class PredictorAgent(Agent):
    name = "predictor"
    topics = (TOPIC_FORECAST,)

    def __init__(self, bus=None, timeout_s: float = 5.0):
        super().__init__(bus, timeout_s=timeout_s)
        self._heads: dict[str, dict] = {}   # horizon -> latest forecast dict
        self._tick: int | None = None
        self.last_consensus: dict | None = None

    async def on_message(self, msg) -> None:
        if msg.topic != TOPIC_FORECAST:
            return
        p = msg.payload
        ts = p["ts"]
        if self._tick is not None and ts != self._tick:
            self._heads = {}
        self._tick = ts
        self._heads[p["horizon"]] = p
        self.last_tick_ts = float(ts)
        consensus = self._consensus(p["symbol"], ts, msg.correlation_id)
        if consensus is not None:
            self.last_consensus = consensus
            self.emit(TOPIC_CONSENSUS, consensus, ts=float(ts),
                      correlation_id=msg.correlation_id)

    def _consensus(self, symbol: str, ts: int, correlation_id: str) -> dict | None:
        live = [pr for pr in self._heads.values()
                if pr.get("status") == "live" and pr.get("warmed_up")]
        all_p = {n: pr["p_up"] for n, pr in self._heads.items()}
        if not live:
            # No tradeable head: emit an observe-only consensus so ARBITER
            # can log WHY it waits (no live head), instead of silence.
            best = max(self._heads.values(), key=lambda pr: abs(pr["p_up"] - 0.5),
                       default=None)
            return {"symbol": symbol, "ts": ts, "tradeable": False,
                    "direction": "FLAT", "p_up": 0.5, "p_down": 0.5,
                    "chosen_horizon": None, "confidence_interval": [0.05, 0.95],
                    "expected_move_bps": 0.0, "uncertainty": 0.45,
                    "model_disagreement": 0.0, "regime": ["UNKNOWN", 0.0],
                    "all_horizons": all_p,
                    "reason": ("no live head" if best is None
                               else f"best head {best['horizon']} is "
                                    f"{best['status']} (not tradeable)")}
        chosen = max(live, key=lambda pr: abs(pr["p_up"] - 0.5))
        return {"symbol": symbol, "ts": ts, "tradeable": True,
                "direction": chosen["direction"], "p_up": chosen["p_up"],
                "p_down": chosen["p_down"],
                "chosen_horizon": chosen["horizon"],
                "confidence_interval": chosen["confidence_interval"],
                "expected_move_bps": chosen["expected_move_bps"],
                "uncertainty": chosen["uncertainty"],
                "model_disagreement": chosen["model_disagreement"],
                "regime": chosen.get("regime", ["UNKNOWN", 0.0]),
                "invalidating_conditions": chosen.get("invalidating_conditions", []),
                "supporting_evidence": chosen.get("supporting_evidence", []),
                "all_horizons": all_p, "reason": ""}
