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

from ..perps import PerpsFeed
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
        # Perps state (Stage 5): OKX funding / OI / liquidations / mark
        # price feed the HUNTER perps detectors via the snapshot payload.
        # Until an event of a kind has actually arrived, that kind is
        # reported unavailable — never faked.
        self.perps = PerpsFeed(symbols=symbols)
        # Last mid per (symbol, exchange) — cross-exchange detection
        # needs >= 2 venues live; one venue is a missing input.
        self._venue_mids: dict[str, dict[str, float]] = {}

    def _perps_payload(self, symbol: str, ts: float) -> dict:
        """Perps summary for one symbol at ``ts``: z-scored features from
        the OKX-sourced PerpsState + raw values + which kinds have ever
        been seen (``available``)."""
        st = self.perps.state(symbol)
        if st is None:
            return {"available": []}
        feats = st.features(int(ts))
        return {"funding_z": round(feats[0], 4), "oi_chg": round(feats[1], 4),
                "liq_flow": round(feats[2], 4), "divergence": round(feats[3], 4),
                "divergence_bps": (round(st.divergence_bps(), 2)
                                   if st.divergence_bps() is not None else None),
                "funding": st.last_funding, "oi": st.last_oi,
                "liq_notional": st.liq_notional(ts),
                "available": [k for k, seen in
                              (("funding", st.seen["funding"]),
                               ("oi", st.seen["oi"]),
                               ("liq", st.seen["liq"]),
                               ("mark", st.seen["mark"])) if seen]}

    def _venues_payload(self, symbol: str) -> dict:
        return dict(self._venue_mids.get(symbol, {}))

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
            "perps": self._perps_payload(symbol, tick.ts),
            "venues": self._venues_payload(symbol),
        }, ts=float(tick.ts))
        self.emit(TOPIC_FEED_HEALTH, {"feeds": self.health_snapshot(tick.ts)},
                  ts=float(tick.ts))

    def ingest_event(self, event) -> None:
        """Stage 1 typed event (data.types Trade / BookUpdate / ...).
        BookUpdates become snapshots (book-first); other kinds update feed
        health and are counted, never dropped silently. Ticks built from a
        BookUpdate carry zero aggressive volume (no trade info in a book).
        Perps kinds (Funding / OpenInterest / Liquidation / MarkPrice)
        update the PerpsFeed — they are the HUNTER perps detectors' only
        input, and a kind with no event yet stays unavailable."""
        from data.types import BookUpdate, Trade
        symbol = getattr(event, "symbol", "UNKNOWN").upper()
        feed = self._feeds.setdefault(symbol, {"last_ts": None, "n_events": 0, "gaps": 0})
        feed["n_events"] += 1
        if feed["last_ts"] is not None and event.ts < feed["last_ts"]:
            feed["gaps"] += 1
        feed["last_ts"] = event.ts
        # Perps routing (also for BookUpdate: the spot-mid leg of the
        # divergence feature comes from a real book, never the index).
        self.perps.on_event(event)
        if isinstance(event, BookUpdate):
            if event.bids and event.asks:
                mid = 0.5 * (event.bids[0][0] + event.asks[0][0])
                self._venue_mids.setdefault(symbol, {})[event.exchange] = mid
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
