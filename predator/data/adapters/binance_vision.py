"""Binance Vision spot adapter (the proven live source).

- WS:  wss://data-stream.binance.vision/stream (combined stream)
- REST: https://data-api.binance.vision/api/v3
- Spot only: no funding / OI / liquidations exist here — those methods raise
  AdapterUnavailable (soft fail), they are NOT silently faked with zeros.
- ``get_mark_price`` on spot returns the last traded price as both mark and
  index (there is no perp mark price on a spot venue).

Kept in sync with v1's ``engine/market_data.parse_spot`` semantics:
aggTrade ``m == True`` means the buyer was maker, i.e. the aggressor SOLD.
"""
from __future__ import annotations

import json
import time
from typing import AsyncIterator

from data.adapters.base import ExchangeAdapter, AdapterUnavailable
from data.types import BookUpdate, Kline, MarkPrice, Trade

_VISION_WS = "wss://data-stream.binance.vision/stream"
_VISION_REST = "https://data-api.binance.vision/api/v3"


class BinanceVisionAdapter(ExchangeAdapter):
    name = "binance_vision"
    market = "spot"
    rest_base = _VISION_REST
    ws_url = _VISION_WS

    # ------------------------------------------------------------- parsing
    @staticmethod
    def parse_message(msg: dict, now: float):
        """Normalize one combined-stream message -> typed event or None."""
        st, d = msg.get("stream", ""), msg.get("data", {})
        if "@depth" in st:
            sym = st.split("@")[0].upper()
            bids = [(float(p), float(q)) for p, q in d.get("bids", d.get("b", []))]
            asks = [(float(p), float(q)) for p, q in d.get("asks", d.get("a", []))]
            if bids and asks:
                return BookUpdate("binance_vision", sym, now, now, bids, asks,
                                  is_snapshot=False,  # depth20@100ms is a delta stream
                                  seq=d.get("u"))
        elif "@aggTrade" in st:
            return Trade("binance_vision", d["s"], d["T"] / 1000, now,
                         float(d["p"]), float(d["q"]), bool(d["m"]),
                         trade_id=str(d.get("a", "")), seq=d.get("l"))
        return None

    # ----------------------------------------------------------------- WS
    async def stream(self, symbol: str) -> AsyncIterator[object]:
        low = symbol.lower()
        streams = [f"{low}@depth20@100ms", f"{low}@aggTrade"]
        url = f"{self.ws_url}?streams={'/'.join(streams)}"
        async for raw in self._ws_messages(url, None):
            try:
                ev = self.parse_message(json.loads(raw), time.time())
            except (KeyError, ValueError, TypeError):
                continue
            if ev is not None:
                yield ev

    # --------------------------------------------------------------- REST
    async def get_mark_price(self, symbol: str) -> MarkPrice:
        j = await self._get("/ticker/price", {"symbol": symbol.upper()})
        now = time.time()
        px = float(j["price"])
        return MarkPrice(self.name, symbol.upper(), now, now, px, index=px)

    async def get_klines(self, symbol: str, interval: str = "1m", limit: int = 100):
        j = await self._get("/klines", {"symbol": symbol.upper(),
                                        "interval": interval, "limit": limit})
        now = time.time()
        out = []
        for k in j:
            out.append(Kline(self.name, symbol.upper(), k[0] / 1000, now, interval,
                             float(k[1]), float(k[2]), float(k[3]), float(k[4]),
                             float(k[5]), end_ts=k[6] / 1000))
        return out
