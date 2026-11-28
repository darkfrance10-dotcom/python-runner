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

Stage 8 — persistence + data_ok gating:
- The multi-horizon engine + regime engine are loaded from the Stage 1
  state store at construction (``core_mh_<name>`` / ``core_regime_<name>``)
  and saved on ``stop()`` (and by the runtime's periodic save), so a
  6 h relay restart resumes the learned state instead of re-warming
  from zero. ``_prev_mid`` (the regime vector's previous mid) is saved
  alongside (``core_quant_<name>``) — without it the first post-restart
  regime vector differs from the uninterrupted run's.
- ``market.feed_health``: when RADAR reports this symbol's feed NOT
  ``data_ok``, every head is forced observe-only through the Stage 3
  monitor path (``CalibrationMonitor.force_observe_only``) — the engine
  keeps learning on whatever ticks arrive, but no forecast from it can
  become a tradeable consensus while the feed is down. When the feed
  recovers the forced demotion is lifted (the skill-based demotion and
  the trust gate still apply). A feed that is down normally delivers no
  ticks at all; the gate covers the stale-data case (ticks arriving
  while the feed is flagged down) and is the second line behind
  SURVIVOR's feed-outage halt.
"""
from __future__ import annotations

import json
import logging

from ..horizons import MultiHorizonLPI
from ..loss_analysis import DEMOTE_EXCESS, DEMOTE_MIN_N
from ..persistence import (load_multi_horizon, load_regime,
                           save_multi_horizon, save_regime)
from ..regime import RegimeEngine, vec_from_tick
from ..types import Tick
from .base import Agent
from .messages import (TOPIC_FEED_HEALTH, TOPIC_FORECAST,
                       TOPIC_LOSS_FEEDBACK, TOPIC_MONITOR,
                       TOPIC_REGIME, TOPIC_SNAPSHOT)

log = logging.getLogger("predator.agents.quant")

QUANT_STATE_VERSION = 1


def quant_state_name(name: str) -> str:
    return f"core_quant_{name}"


class QuantAgent(Agent):
    name = "quant"
    topics = (TOPIC_SNAPSHOT, TOPIC_FEED_HEALTH, TOPIC_LOSS_FEEDBACK)

    def __init__(self, bus=None, symbol: str = "BTCUSDT", horizons=None,
                 warmup_labels: int = 500, use_perps: bool = False,
                 regime_min_samples: int = 2000, timeout_s: float = 5.0,
                 store=None, name: str = "default"):
        super().__init__(bus, timeout_s=timeout_s)
        self.symbol = symbol.upper()
        self.store = store
        self._persist_name = name
        self.state_name = quant_state_name(name)
        self.engine = MultiHorizonLPI(self.symbol, horizons=horizons,
                                      warmup_labels=warmup_labels,
                                      use_perps=use_perps)
        self.regime = RegimeEngine(min_samples=regime_min_samples)
        self._prev_mid: float | None = None
        self.last_forecasts: dict = {}
        self.last_regime: tuple = ("UNKNOWN", 0.0)
        self.feed_ok: bool = True  # latest RADAR verdict for this symbol
        if store is not None:
            self._load()

    # ------------------------------------------------------------ persistence (Stage 8)
    def save(self, run_id: str = "") -> None:
        if self.store is None:
            return
        save_multi_horizon(self.store, self._persist_name,
                           self.engine, run_id)
        save_regime(self.store, self._persist_name,
                    self.regime, run_id)
        self.store.save_state(self.state_name, QUANT_STATE_VERSION,
                              json.dumps({"version": QUANT_STATE_VERSION,
                                          "prev_mid": self._prev_mid,
                                          "feed_ok": self.feed_ok,
                                          "last_regime": list(self.last_regime)}),
                              run_id)

    def _load(self) -> None:
        name = self._persist_name
        mh = load_multi_horizon(self.store, name)
        if mh is not None:
            self.engine = mh
        rg = load_regime(self.store, name)
        if rg is not None:
            self.regime = rg
        rec = self.store.load_state(self.state_name,
                                    expected_version=QUANT_STATE_VERSION)
        if rec is None:
            return
        try:
            d = rec.payload_json()
            if d.get("version") != QUANT_STATE_VERSION:
                return
            self._prev_mid = d.get("prev_mid")
            self.feed_ok = bool(d.get("feed_ok", True))
            lr = d.get("last_regime")
            if lr is not None:
                # The regime context of the first post-restart forecast:
                # without it the evidence / invalidation lines of that
                # one forecast differ from the uninterrupted run.
                self.last_regime = (str(lr[0]), float(lr[1]))
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            log.warning("quant: stored payload unusable (%s); starting fresh", e)

    async def stop(self) -> None:
        self.save()
        await super().stop()

    def close(self) -> None:
        self.regime.close()

    # ------------------------------------------------------------ data_ok gate (Stage 8)
    def _apply_feed_health(self, data_ok: bool, reason: str = "") -> None:
        """Force / lift observe-only on every head from a feed verdict."""
        if data_ok and not self.feed_ok:
            self.feed_ok = True
            for mon in self.engine.monitors.values():
                mon.clear_forced_observe_only()
            log.info("quant %s: feed recovered — forced observe-only lifted",
                     self.symbol)
        elif not data_ok and self.feed_ok:
            self.feed_ok = False
            for mon in self.engine.monitors.values():
                mon.force_observe_only(reason or "feed down (data_ok=False)")
            log.warning("quant %s: feed down — all heads forced observe-only",
                        self.symbol)

    async def on_message(self, msg) -> None:
        if msg.topic == TOPIC_LOSS_FEEDBACK:
            # Stage 9 — loss-driven demotion through the EXISTING
            # monitor path. QUANT re-checks the bar itself (the LOSS
            # agent reports; QUANT decides): >= 20 resolved trades and
            # a loss rate exceeding the stated expectation by >= 0.15.
            # A forged / weak report demotes nothing.
            head = str(msg.payload.get("head") or "")
            n = int(msg.payload.get("n") or 0)
            excess = float(msg.payload.get("excess") or 0.0)
            mon = self.engine.monitors.get(head)
            if mon is not None and n >= DEMOTE_MIN_N and excess >= DEMOTE_EXCESS:
                mon.demote(str(msg.payload.get("reason")
                               or "loss rate persistently above expectation"))
            return
        if msg.topic == TOPIC_FEED_HEALTH:
            feeds = (msg.payload or {}).get("feeds") or {}
            feed = feeds.get(self.symbol)
            if feed is not None:
                self._apply_feed_health(
                    bool(feed.get("data_ok", True)),
                    reason=(f"feed down (staleness "
                            f"{feed.get('staleness_s', '?')}s)"))
            return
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
