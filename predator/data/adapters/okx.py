"""OKX USDT-SWAP adapter (PRIMARY perps source — probe 28 Nov 2026).

Probe verdict (GitHub Actions runner, run 46155771441):
- REST www.okx.com: HTTP 200 on tickers (227 ms), books (183 ms),
  funding-rate (144 ms). Fully reachable from US runners.
- WS ws.okx.com:8443/ws/v5/public: OK (575 ms, trade received).

OKX is the only venue where the full perps set (funding, OI, mark price,
liquidations, klines) is reachable from a runner, so it is the primary
perps source for v2. Bybit is the WS-only secondary; Binance Vision is the
spot anchor.

Channels (public): trades, books5 (top 5, with seqId/prevSeqId for gap
detection), tickers, funding-rate, open-interest, liquidation-orders,
mark-price, candle1m. Instrument id: "BTCUSDT" -> "BTC-USDT-SWAP".
"""
from __future__ import annotations

import json
import time
from typing import AsyncIterator

from data.adapters.base import ExchangeAdapter, AdapterUnavailable
from data.types import BookUpdate, Funding, Kline, Liquidation, MarkPrice, OpenInterest, Trade

_WS = "wss://ws.okx.com:8443/ws/v5/public"
_REST = "https://www.okx.com"


def _swap(symbol: str) -> str:
    s = symbol.upper()
    if s.endswith("USDT"):
        return f"{s[:-4]}-USDT-SWAP"
    return s


class OkxAdapter(ExchangeAdapter):
    name = "okx"
    market = "perp"
    rest_base = _REST
    ws_url = _WS

    def to_exchange_symbol(self, symbol: str) -> str:
        return _swap(symbol)

    def from_exchange_symbol(self, inst: str) -> str:
        return inst.replace("-", "").replace("SWAP", "")

    # ------------------------------------------------------------- parsing
    @staticmethod
    def parse_message(msg: dict, now: float):
        """Normalize one OKX public message -> typed event(s) or None."""
        arg = msg.get("arg", {})
        channel = arg.get("channel", "")
        inst = arg.get("instId", "")
        sym = inst.replace("-", "").replace("SWAP", "")
        data = msg.get("data")
        if not channel or not data:
            return None
        if channel == "trades":
            d = data[0]
            return Trade("okx", sym, int(d["ts"]) / 1000, now,
                         float(d["px"]), float(d["sz"]), d.get("side") == "sell",
                         trade_id=str(d.get("tradeId", "")), seq=None)
        if channel in ("books", "books5"):
            d = data[0]
            # OKX levels are [px, qty, liquidated-orders, order-count].
            return BookUpdate("okx", sym, int(d["ts"]) / 1000, now,
                              [(float(l[0]), float(l[1])) for l in d.get("bids", [])],
                              [(float(l[0]), float(l[1])) for l in d.get("asks", [])],
                              is_snapshot=msg.get("action") == "snapshot",
                              seq=int(d["seqId"]) if d.get("seqId") else None,
                              prev_seq=int(d["prevSeqId"]) if d.get("prevSeqId") else None)
        if channel == "tickers":
            d = data[0]
            return MarkPrice("okx", sym, int(d["ts"]) / 1000, now,
                             float(d["markPx"]) if d.get("markPx") else float(d["last"]),
                             index=float(d["idxPx"]) if d.get("idxPx") else None)
        if channel == "funding-rate":
            d = data[0]
            return Funding("okx", sym, int(d["ts"]) / 1000, now,
                           float(d["fundingRate"]),
                           next_funding_ts=int(d["fundingTime"]) / 1000 if d.get("fundingTime") else None)
        if channel == "open-interest":
            d = data[0]
            return OpenInterest("okx", sym, int(d["ts"]) / 1000, now,
                                float(d["oi"]))
        if channel == "liquidation-orders":
            d = data[0]
            det = (d.get("details") or [{}])[0]
            side = det.get("side", "")
            return Liquidation("okx", sym, int(d["ts"]) / 1000, now,
                               "long" if side == "buy" else "short",
                               float(det.get("bkPx") or det.get("px") or 0),
                               float(det.get("sz") or 0))
        if channel == "mark-price":
            d = data[0]
            return MarkPrice("okx", sym, int(d["ts"]) / 1000, now,
                             float(d["markPx"]))
        if channel.startswith("candle"):
            d = data[0]
            return Kline("okx", sym, int(d["ts"]) / 1000, now,
                         channel[6:], float(d["o"]), float(d["h"]),
                         float(d["l"]), float(d["c"]), float(d["vol"]))
        return None

    # ----------------------------------------------------------------- WS
    async def stream(self, symbol: str) -> AsyncIterator[object]:
        inst = self.to_exchange_symbol(symbol)
        args = [{"channel": c, "instId": inst} for c in
                ("trades", "books5", "tickers", "funding-rate",
                 "open-interest", "liquidation-orders", "mark-price")]
        sub = {"op": "subscribe", "args": args}
        async for raw in self._ws_messages(self.ws_url, sub):
            try:
                d = json.loads(raw)
            except (KeyError, ValueError, TypeError):
                continue
            # A rejected subscribe must fail LOUD, never hang silently.
            if isinstance(d, dict) and d.get("event") == "error":
                raise AdapterUnavailable(
                    f"OKX subscribe error: {d.get('msg')} (code {d.get('code')})")
            try:
                ev = self.parse_message(d, time.time())
            except (KeyError, ValueError, TypeError):
                continue
            if ev is not None:
                yield ev

    # --------------------------------------------------------------- REST
    async def get_funding(self, symbol: str) -> Funding:
        j = await self._get("/api/v5/public/funding-rate",
                            {"instId": self.to_exchange_symbol(symbol)})
        row = j["data"][0]
        now = time.time()
        return Funding(self.name, symbol.upper(), now, now,
                       float(row["fundingRate"]),
                       next_funding_ts=int(row["fundingTime"]) / 1000
                       if row.get("fundingTime") else None)

    async def get_open_interest(self, symbol: str) -> OpenInterest:
        j = await self._get("/api/v5/public/open-interest",
                            {"instType": "SWAP",
                             "instId": self.to_exchange_symbol(symbol)})
        row = j["data"][0]
        return OpenInterest(self.name, symbol.upper(), int(row["ts"]) / 1000,
                            time.time(), float(row["oi"]))

    async def get_mark_price(self, symbol: str) -> MarkPrice:
        # Primary: public mark-price endpoint (instType + instId).
        # Fallback: singular market ticker, which also carries markPx.
        # (/api/v5/market/mark-price does NOT exist — 404, found live 28 Nov 2026.)
        try:
            j = await self._get("/api/v5/public/mark-price",
                                {"instType": "SWAP",
                                 "instId": self.to_exchange_symbol(symbol)})
            row = j["data"][0]
            return MarkPrice(self.name, symbol.upper(), int(row["ts"]) / 1000,
                             time.time(), float(row["markPx"]))
        except AdapterUnavailable:
            j = await self._get("/api/v5/market/ticker",
                                {"instId": self.to_exchange_symbol(symbol)})
            row = j["data"][0]
            return MarkPrice(self.name, symbol.upper(), int(row["ts"]) / 1000,
                             time.time(), float(row["markPx"]))

    async def get_klines(self, symbol: str, interval: str = "1m", limit: int = 100):
        j = await self._get("/api/v5/market/candles",
                            {"instId": self.to_exchange_symbol(symbol),
                             "bar": interval, "limit": limit})
        now = time.time()
        return [Kline(self.name, symbol.upper(), int(k[0]) / 1000, now, interval,
                      float(k[1]), float(k[2]), float(k[3]), float(k[4]),
                      float(k[5])) for k in j["data"]]

    async def get_liquidations(self, symbol: str, limit: int = 100):
        j = await self._get("/api/v5/public/liquidation-orders",
                            {"instType": "SWAP", "uly": symbol.upper()[:-4] + "-USDT",
                             "limit": min(limit, 100)})
        now = time.time()
        out = []
        for row in j["data"]:
            det = (row.get("details") or [{}])[0]
            out.append(Liquidation(self.name, symbol.upper(),
                                   int(row["ts"]) / 1000, now,
                                   "long" if det.get("side") == "buy" else "short",
                                   float(det.get("bkPx") or det.get("px") or 0),
                                   float(det.get("sz") or 0)))
        return out
