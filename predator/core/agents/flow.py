"""Stage 4 — FLOW agent (Part 4).

Aggressive transaction-flow analysis from RADAR snapshots: order-flow
imbalance, buy/sell intensity and Hawkes excitation (Stage 2, kept by OOS
evidence — ``core/lpi.py`` ``HawkesFlow``). Consumes ``market.snapshot``,
emits ``flow.metrics`` per tick:

- ``net_flow``: aggressive buy − sell volume this tick.
- ``ofi``: (buy − sell) / (buy + sell), in [-1, 1].
- ``hawkes_ratio``: log buy/sell exponential-kernel intensity ratio.
- ``flow_z``: z-score of the windowed net flow (EWZ, same normalizer as LPI).
- ``acceleration``: change in the Hawkes ratio vs the previous tick —
  a burst of aggressive buying raises the ratio for ~20 ticks (beta 0.05).

No trading decision is made here; FLOW is measurement only.
"""
from __future__ import annotations

import json
import logging
import math
from collections import deque

from ..lpi import EWZ, HawkesFlow
from .base import Agent
from .messages import TOPIC_FLOW, TOPIC_SNAPSHOT

log = logging.getLogger("predator.agents.flow")

FLOW_STATE_VERSION = 1


def flow_state_name(name: str) -> str:
    return f"core_flow_{name}"


class FlowAgent(Agent):
    name = "flow"
    topics = (TOPIC_SNAPSHOT,)

    def __init__(self, bus=None, window: int = 10, timeout_s: float = 5.0,
                 store=None, name: str = "default"):
        super().__init__(bus, timeout_s=timeout_s)
        self.window = window
        self.store = store
        self.state_name = flow_state_name(name)
        self._flows: dict[str, deque] = {}
        self._zf: dict[str, EWZ] = {}
        self._hawkes: dict[str, HawkesFlow] = {}
        self._prev_ratio: dict[str, float] = {}
        self.last_metrics: dict[str, dict] = {}
        if store is not None:
            self._load()

    # ------------------------------------------------------------ persistence (Stage 8)
    def state_dict(self) -> dict:
        return {"version": FLOW_STATE_VERSION, "window": self.window,
                "symbols": {s: {"flows": list(self._flows.get(s, [])),
                                "zf": (self._zf[s].state_dict()
                                       if s in self._zf else None),
                                "hawkes": (self._hawkes[s].state_dict()
                                           if s in self._hawkes else None),
                                "prev_ratio": self._prev_ratio.get(s)}
                          for s in set(self._flows) | set(self._zf)
                          | set(self._hawkes) | set(self._prev_ratio)},
                "last_metrics": {s: dict(m)
                                 for s, m in self.last_metrics.items()}}

    def save(self, run_id: str = "") -> None:
        if self.store is None:
            return
        self.store.save_state(self.state_name, FLOW_STATE_VERSION,
                              json.dumps(self.state_dict()), run_id)

    def _load(self) -> None:
        rec = self.store.load_state(self.state_name,
                                    expected_version=FLOW_STATE_VERSION)
        if rec is None:
            return
        try:
            d = rec.payload_json()
            if d.get("version") != FLOW_STATE_VERSION:
                return
            self.window = int(d.get("window", self.window))
            for s, sd in (d.get("symbols") or {}).items():
                self._flows[s] = deque(sd.get("flows", []), maxlen=self.window)
                if sd.get("zf") is not None:
                    self._zf[s] = EWZ.from_state(sd["zf"])
                if sd.get("hawkes") is not None:
                    self._hawkes[s] = HawkesFlow.from_state(sd["hawkes"])
                if sd.get("prev_ratio") is not None:
                    self._prev_ratio[s] = float(sd["prev_ratio"])
            self.last_metrics = {s: dict(m)
                                 for s, m in (d.get("last_metrics") or {}).items()}
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            log.warning("flow: stored payload unusable (%s); starting fresh", e)

    async def stop(self) -> None:
        self.save()
        await super().stop()

    async def on_message(self, msg) -> None:
        if msg.topic != TOPIC_SNAPSHOT:
            return
        p = msg.payload
        symbol = p["symbol"]
        flows = self._flows.setdefault(symbol, deque(maxlen=self.window))
        zf = self._zf.setdefault(symbol, EWZ())
        hawkes = self._hawkes.setdefault(symbol, HawkesFlow())
        buy, sell = float(p["buy_vol"]), float(p["sell_vol"])
        net = buy - sell
        flows.append(net)
        flow_z = zf.z(sum(flows))
        ratio = hawkes.update(buy, sell)
        prev = self._prev_ratio.get(symbol, ratio)
        self._prev_ratio[symbol] = ratio
        tot = buy + sell
        metrics = {"symbol": symbol, "ts": p["ts"], "mid": p["mid"],
                   "net_flow": round(net, 4),
                   "ofi": round(net / tot, 4) if tot > 0 else 0.0,
                   "hawkes_ratio": round(ratio, 4),
                   "acceleration": round(ratio - prev, 4),
                   "flow_z": round(flow_z, 4),
                   "buy_vol": buy, "sell_vol": sell}
        self.last_metrics[symbol] = metrics
        self.last_tick_ts = float(p["ts"])
        self.emit(TOPIC_FLOW, metrics, ts=float(p["ts"]),
                  correlation_id=msg.correlation_id)
