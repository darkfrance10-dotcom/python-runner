"""Stage 4 — QUANT agent (Part 4).

Advanced math/stats modeling: wraps the Stage 3 multi-horizon engine
(``core/horizons.py`` ``MultiHorizonLPI``) + calibration monitors
(``core/monitoring.py``) + the HMM regime engine (``core/regime.py``).
Consumes ``market.snapshot``, emits per tick:

- ``prediction.forecast``: one full ``Prediction`` dict per horizon
  (direction, calibrated p_up, CI, expected move, horizon, invalidation
  conditions, evidence, model disagreement, uncertainty, status).
- ``quant.monitor``: per-head skill / trust summary (``skill_table``).
- ``regime.state``: (name, confidence, mode) from the regime engine.

The engine is owned ONLY here — PREDICTOR never steps a model, it only
selects among QUANT's forecasts. Regime input to the engine is the
previous tick's regime (the engine cannot see the future); the regime
engine itself is fed from the tick + the LPI's latest flow features.
"""
from __future__ import annotations

from ..horizons import MultiHorizonLPI
from ..regime import RegimeEngine, vec_from_tick
from ..types import Tick
from .base import Agent
from .messages import (TOPIC_FORECAST, TOPIC_MONITOR, TOPIC_REGIME,
                       TOPIC_SNAPSHOT)


class QuantAgent(Agent):
    name = "quant"
    topics = (TOPIC_SNAPSHOT,)

    def __init__(self, bus=None, symbol: str = "BTCUSDT", horizons=None,
                 warmup_labels: int = 500, use_perps: bool = False,
                 regime_min_samples: int = 2000, timeout_s: float = 5.0):
        super().__init__(bus, timeout_s=timeout_s)
        self.symbol = symbol.upper()
        self.engine = MultiHorizonLPI(self.symbol, horizons=horizons,
                                      warmup_labels=warmup_labels,
                                      use_perps=use_perps)
        self.regime = RegimeEngine(min_samples=regime_min_samples)
        self._prev_mid: float | None = None
        self.last_forecasts: dict = {}
        self.last_regime: tuple = ("UNKNOWN", 0.0)

    async def on_message(self, msg) -> None:
        if msg.topic != TOPIC_SNAPSHOT:
            return
        p = msg.payload
        if p["symbol"] != self.symbol:
            return
        tick = Tick(ts=int(p["ts"]),
                    bids=tuple((float(a), float(b)) for a, b in p["bids"]),
                    asks=tuple((float(a), float(b)) for a, b in p["asks"]),
                    buy_vol=float(p["buy_vol"]), sell_vol=float(p["sell_vol"]))
        # Regime from the previous tick's features (no lookahead: the
        # regime used for THIS tick's forecast was computed before it).
        regime = self.last_regime
        vec = vec_from_tick(tick, prev_mid=self._prev_mid)
        self._prev_mid = tick.mid
        self.last_regime = self.regime.update(vec)
        preds = self.engine.step(tick, regime=regime)
        self.last_forecasts = {n: pr.as_dict() for n, pr in preds.items()}
        self.last_tick_ts = float(p["ts"])
        for name, pred in self.last_forecasts.items():
            self.emit(TOPIC_FORECAST, pred, ts=float(p["ts"]),
                      correlation_id=msg.correlation_id)
        self.emit(TOPIC_MONITOR, {"symbol": self.symbol, "ts": p["ts"],
                                  "heads": self.engine.skill_table()},
                  ts=float(p["ts"]), correlation_id=msg.correlation_id)
        self.emit(TOPIC_REGIME, {"symbol": self.symbol, "ts": p["ts"],
                                 "regime": list(self.last_regime),
                                 "mode": self.regime.mode},
                  ts=float(p["ts"]), correlation_id=msg.correlation_id)

    def close(self) -> None:
        self.regime.close()
