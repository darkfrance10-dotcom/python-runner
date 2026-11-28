"""Stage 4 — LIQUIDITY agent (Part 4).

Book structure from typed BookUpdate events (via RADAR snapshots, which
carry the full top-5 book): depth, replenishment, cancellations (proxy),
liquidity concentrations. Emits ``liquidity.state`` per tick:

- ``bid_depth`` / ``ask_depth``: total top-5 notional-ish depth (qty sums).
- ``imbalance``: (bid − ask) / (bid + ask), in [-1, 1].
- ``spread_bps``: top-of-book spread.
- ``top_share``: share of the best level in its side's depth (concentration).
- ``depth_delta``: change in total depth vs the previous snapshot, net of
  the aggressive volume that traded (a proxy for adds minus cancels —
  the book alone cannot separate an add from a cancel that never printed,
  so this is labeled a proxy, not a measured cancel count).
- ``cancel_proxy``: max(0, -depth_delta) — the vanished-depth leg of the
  proxy above. TRUE per-order cancel counts are NOT available: Stage 1
  typed events carry L2 book updates, not individual order add/cancel
  messages (no public OKX/Bybit WS topic exposes them) — Stage 5 records
  this as a limitation and uses the proxy, labelled as such.
- ``replenishment``: depth added on the bid (ask) side after a trade ate
  into it — positive when the book refills.

Cancellations proper need per-order add/cancel events (Stage 1 adapters
do not expose them yet); the proxy + the honest label are the Stage 4
scope, full cancel tracking is Stage 5.
"""
from __future__ import annotations

import json
import logging

from .base import Agent
from .messages import TOPIC_LIQUIDITY, TOPIC_SNAPSHOT

log = logging.getLogger("predator.agents.liquidity")

LIQUIDITY_STATE_VERSION = 1


def liquidity_state_name(name: str) -> str:
    return f"core_liquidity_{name}"


class LiquidityAgent(Agent):
    name = "liquidity"
    topics = (TOPIC_SNAPSHOT,)

    def __init__(self, bus=None, timeout_s: float = 5.0,
                 store=None, name: str = "default"):
        super().__init__(bus, timeout_s=timeout_s)
        self.store = store
        self.state_name = liquidity_state_name(name)
        self._prev: dict[str, dict] = {}
        self.last_state: dict[str, dict] = {}
        if store is not None:
            self._load()

    # ------------------------------------------------------------ persistence (Stage 8)
    def save(self, run_id: str = "") -> None:
        """Only ``_prev`` affects future outputs (the depth-delta proxy
        of the first post-restart tick); ``last_state`` is diagnostic."""
        if self.store is None:
            return
        self.store.save_state(self.state_name, LIQUIDITY_STATE_VERSION,
                              json.dumps({"version": LIQUIDITY_STATE_VERSION,
                                          "prev": self._prev}), run_id)

    def _load(self) -> None:
        rec = self.store.load_state(self.state_name,
                                    expected_version=LIQUIDITY_STATE_VERSION)
        if rec is None:
            return
        try:
            d = rec.payload_json()
            if d.get("version") != LIQUIDITY_STATE_VERSION:
                return
            self._prev = {s: dict(v) for s, v in (d.get("prev") or {}).items()}
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            log.warning("liquidity: stored payload unusable (%s); starting fresh", e)

    async def stop(self) -> None:
        self.save()
        await super().stop()

    async def on_message(self, msg) -> None:
        if msg.topic != TOPIC_SNAPSHOT:
            return
        p = msg.payload
        symbol = p["symbol"]
        bids, asks = p["bids"], p["asks"]
        bid_depth = sum(q for _, q in bids)
        ask_depth = sum(q for _, q in asks)
        tot = bid_depth + ask_depth
        imbalance = (bid_depth - ask_depth) / tot if tot > 0 else 0.0
        top_bid_share = bids[0][1] / bid_depth if bid_depth > 0 else 0.0
        top_ask_share = asks[0][1] / ask_depth if ask_depth > 0 else 0.0
        prev = self._prev.get(symbol)
        traded = float(p["buy_vol"]) + float(p["sell_vol"])
        if prev is None:
            depth_delta, replenishment = 0.0, 0.0
        else:
            # Depth change net of what traded: positive = net adds,
            # negative = net cancels / consumption beyond the print.
            depth_delta = tot - prev["total_depth"] + traded
            replenishment = max(0.0, bid_depth - prev["bid_depth"]) + max(
                0.0, ask_depth - prev["ask_depth"])
        state = {"symbol": symbol, "ts": p["ts"], "mid": p["mid"],
                 "bid_depth": round(bid_depth, 4),
                 "ask_depth": round(ask_depth, 4),
                 "imbalance": round(imbalance, 4),
                 "spread_bps": p.get("spread_bps", 0.0),
                 "top_bid_share": round(top_bid_share, 4),
                 "top_ask_share": round(top_ask_share, 4),
                 "depth_delta_proxy": round(depth_delta, 4),
                 "cancel_proxy": round(max(0.0, -depth_delta), 4),
                 "replenishment": round(replenishment, 4)}
        self._prev[symbol] = {"total_depth": tot, "bid_depth": bid_depth,
                              "ask_depth": ask_depth}
        self.last_state[symbol] = state
        self.last_tick_ts = float(p["ts"])
        self.emit(TOPIC_LIQUIDITY, state, ts=float(p["ts"]),
                  correlation_id=msg.correlation_id)
