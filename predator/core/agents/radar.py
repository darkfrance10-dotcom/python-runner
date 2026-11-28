"""Stage 4 — RADAR agent (Part 4).

Continuous monitoring of all supported markets (BTC/ETH/SOL, spot + perps)
via the Stage 1 DataLayer typed events. In this stage the entry point is
``ingest_tick`` (core Tick, the Stage 2/3 unit) plus ``ingest_event`` for
Stage 1 typed events (Trade / BookUpdate / Funding / ...); the Stage 8
runtime will feed it from ``DataLayer.events()``.

Emits, per tick:
- ``market.snapshot``: mid, spread, book (top 5), aggressive volumes,
  per-symbol feed health inline.
- ``market.feed_health``: per-feed ``data_ok`` / staleness / gaps.

Feed health: a feed is ``data_ok`` while events keep arriving (staleness
measured on EVENT time, never wall clock — audit F-14/F-06). A feed with
no event for ``stale_after_s`` event-seconds is flagged down, never
silently treated as a quiet market.
"""
from __future__ import annotations

import math

from ..types import Tick
from .base import Agent
from .messages import TOPIC_FEED_HEALTH, TOPIC_SNAPSHOT

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")


class RadarAgent(Agent):
    name = "radar"
    topics = ()  # RADAR consumes external input, not bus messages

    def __init__(self, bus=None, symbols=SYMBOLS, stale_after_s: float = 15.0, timeout_s: float = 5.0):
        super().__init__(bus, timeout_s=timeout_s)
        self.symbols = [s.upper() for s in symbols]
        # symbol -> {last_ts, n_events, gaps}
        self._feeds: dict[str, dict] = {
            s: {"last_ts": None, "n_events": 0, "gaps": 0} for s in self.symbols}
        self.stale_after_s = stale_after_s
        self.last_tick: Tick | None = None
        self.last_symbol: str | None = None

    # ------------------------------------------------------------ ingestion
    def ingest_tick(self, tick: Tick, symbol: str = "BTCUSDT") -> None:
        symbol = symbol.upper()
        feed = self._feeds.setdefault(symbol, {"last_ts": None, "n_events": 0, "gaps": 0})
        if feed["last_ts"] is not None and tick.ts < feed["last_ts"]:
            feed["gaps"] += 1  # out-of-order tick: counted, never reordered silently
        feed["last_ts"] = tick.ts
        feed["n_events"] += 1
        self.last_tick, self.last_symbol = tick, symbol
        self.last_tick_ts = float(tick.ts)
        mid = tick.mid
        spread_bps = ((tick.asks[0][0] - tick.bids[0][0]) / mid * 1e4) if mid else 0.0
        self.emit(TOPIC_SNAPSHOT, {
            "symbol": symbol, "ts": tick.ts, "mid": mid,
            "bids": [list(l) for l in tick.bids],
            "asks": [list(l) for l in tick.asks],
            "buy_vol": tick.buy_vol, "sell_vol": tick.sell_vol,
            "spread_bps": round(spread_bps, 3),
            "feed": self._feed_health(symbol, tick.ts),
        }, ts=float(tick.ts))
        self.emit(TOPIC_FEED_HEALTH, {"feeds": self.health_snapshot(tick.ts)},
                  ts=float(tick.ts))

    def ingest_event(self, event) -> None:
        """Stage 1 typed event (data.types Trade / BookUpdate / ...).
        BookUpdates become snapshots (book-first); other kinds update feed
        health and are counted, never dropped silently. Ticks built from a
        BookUpdate carry zero aggressive volume (no trade info in a book)."""
        from data.types import BookUpdate, Trade
        symbol = getattr(event, "symbol", "UNKNOWN").upper()
        feed = self._feeds.setdefault(symbol, {"last_ts": None, "n_events": 0, "gaps": 0})
        feed["n_events"] += 1
        if feed["last_ts"] is not None and event.ts < feed["last_ts"]:
            feed["gaps"] += 1
        feed["last_ts"] = event.ts
        if isinstance(event, BookUpdate):
            tick = Tick(ts=int(event.ts),
                        bids=tuple((float(p), float(q)) for p, q in event.bids),
                        asks=tuple((float(p), float(q)) for p, q in event.asks),
                        buy_vol=0.0, sell_vol=0.0)
            self.ingest_tick(tick, symbol=symbol)
        elif isinstance(event, Trade):
            # A trade alone is not a book: health only (the next BookUpdate
            # carries the snapshot). Never invent a book from a trade.
            self.emit(TOPIC_FEED_HEALTH, {"feeds": self.health_snapshot(event.ts)},
                      ts=float(event.ts))

    # ------------------------------------------------------------ health
    def _feed_health(self, symbol: str, now_ts: float) -> dict:
        feed = self._feeds[symbol]
        staleness = 0.0 if feed["last_ts"] is None else max(0.0, now_ts - feed["last_ts"])
        return {"symbol": symbol, "data_ok": staleness <= self.stale_after_s,
                "staleness_s": round(staleness, 3), "n_events": feed["n_events"],
                "gaps": feed["gaps"]}

    def health_snapshot(self, now_ts: float) -> dict:
        out = {}
        for symbol in self._feeds:
            out[symbol] = self._feed_health(symbol, now_ts)
        return out
