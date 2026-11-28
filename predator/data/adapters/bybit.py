"""Bybit USDT-perpetual adapter (PARTIAL source — probe 28 Nov 2026).

Probe verdict (GitHub Actions runner, run 46155771441):
- REST api.bybit.com: HTTP 403 on every endpoint — CloudFront country block
  ("configured to block access from your country"). Funding history, OI and
  klines via REST are DEAD from US runners.
- WS stream.bybit.com/v5/public/linear: OK (590 ms, orderbook snapshot
  received). Trades, book, tickers (mark price + funding rate) and
  liquidations all flow over WS.

Consequence: this adapter serves WS streams as its primary path and treats
REST as best-effort — every REST method fails soft with AdapterUnavailable
on a 403 (the supervisor marks the feed degraded, never crashes). Funding
rate and mark price ALSO arrive over the ``tickers`` WS topic, so the two
most decision-relevant perps fields survive without REST. Open interest has
no public WS topic on Bybit: it is genuinely unavailable from US runners
(use OKX for OI).

Topics (v5 public linear): publicTrade.{sym}, orderbook.1.{sym},
tickers.{sym}, liquidation.{sym}.
"""
from __future__ import annotations

import json
import time
from typing import AsyncIterator

from data.adapters.base import ExchangeAdapter, AdapterUnavailable
from data.types import BookUpdate, Funding, Kline, Liquidation, MarkPrice, OpenInterest, Trade

_WS = "wss://stream.bybit.com/v5/public/linear"
_REST = "https://api.bybit.com"


class BybitAdapter(ExchangeAdapter):
    name = "bybit"
    market = "perp"
    rest_base = _REST
    ws_url = _WS

    # ------------------------------------------------------------- parsing
    @staticmethod
    def parse_message(msg: dict, now: float):
        """Normalize one Bybit v5 public message -> typed event(s) or None.

        Returns a single event or a list (tickers carry mark + funding).
        """
        topic = msg.get("topic", "")
        data = msg.get("data")
        if not topic or data is None:
            return None
        ts = msg.get("ts", now * 1000) / 1000
        if topic.startswith("publicTrade."):
            d = data[0] if isinstance(data, list) else data
            return Trade("bybit", d["s"], d["T"] / 1000, now,
                         float(d["p"]), float(d.get("v", d.get("q"))),
                         d.get("S") == "Sell",
                         trade_id=str(d.get("i", "")), seq=None)
        if topic.startswith("orderbook."):
            return BookUpdate("bybit", data["s"], ts, now,
                              [(float(p), float(q)) for p, q in data.get("b", [])],
                              [(float(p), float(q)) for p, q in data.get("a", [])],
                              is_snapshot=msg.get("type") == "snapshot",
                              seq=data.get("seq"))
        if topic.startswith("tickers."):
            out = []
            if data.get("markPrice"):
                out.append(MarkPrice("bybit", data["symbol"], ts, now,
                                     float(data["markPrice"]),
                                     index=float(data["indexPrice"]) if data.get("indexPrice") else None))
            if data.get("fundingRate") not in (None, ""):
                out.append(Funding("bybit", data["symbol"], ts, now,
                                   float(data["fundingRate"]),
                                   next_funding_ts=(float(data["nextFundingTime"]) / 1000
                                                    if data.get("nextFundingTime") else None),
                                   mark_price=float(data["markPrice"]) if data.get("markPrice") else None))
            return out or None
        if topic.startswith("liquidation."):
            d = data[0] if isinstance(data, list) else data
            side = d.get("side", "")
            ut = d.get("updatedTime")
            liq_ts = ut / 1000 if isinstance(ut, (int, float)) else ts
            return Liquidation("bybit", d["symbol"], liq_ts, now,
                               "long" if side == "Buy" else "short",
                               float(d["price"]), float(d["size"]))
        return None

    # ----------------------------------------------------------------- WS
    async def stream(self, symbol: str) -> AsyncIterator[object]:
        # NOTE: NO liquidation topic here. `liquidation.BTCUSDT` is rejected
        # by the linear public stream ("error:handler not found", proven live
        # 28 Nov 2026, run 46158505201) — and one bad topic rejects the WHOLE
        # subscribe, so the stream would go silent. Liquidations come from
        # OKX (primary source) instead; the parse branch below stays for
        # completeness if Bybit ever serves the topic.
        sub = {"op": "subscribe", "args": [
            f"publicTrade.{symbol}", f"orderbook.1.{symbol}",
            f"tickers.{symbol}"]}
        async for raw in self._ws_messages(self.ws_url, sub):
            try:
                d = json.loads(raw)
            except (KeyError, ValueError, TypeError):
                continue
            # A rejected subscribe must fail LOUD, never hang silently.
            if isinstance(d, dict) and d.get("success") is False:
                raise AdapterUnavailable(
                    f"Bybit subscribe rejected: {d.get('ret_msg')}")
            try:
                ev = self.parse_message(d, time.time())
            except (KeyError, ValueError, TypeError):
                continue
            if ev is None:
                continue
            if isinstance(ev, list):
                for e in ev:
                    yield e
            else:
                yield ev

    # --------------------------------------------------------------- REST
    # Best-effort only: 403 from US runners (CloudFront country block).
    # Each method converts any failure into AdapterUnavailable (soft fail).
    async def get_funding(self, symbol: str) -> Funding:
        j = await self._get("/v5/market/funding/history",
                            {"category": "linear", "symbol": symbol.upper(), "limit": 1})
        row = j["result"]["list"][0]
        now = time.time()
        return Funding(self.name, symbol.upper(), now, now, float(row["fundingRate"]))

    async def get_open_interest(self, symbol: str) -> OpenInterest:
        j = await self._get("/v5/market/open-interest",
                            {"category": "linear", "symbol": symbol.upper(),
                             "intervalTime": "5min", "limit": 1})
        row = j["result"]["list"][0]
        return OpenInterest(self.name, symbol.upper(), row["timestamp"] / 1000,
                            time.time(), float(row["openInterest"]))

    async def get_mark_price(self, symbol: str) -> MarkPrice:
        j = await self._get("/v5/market/tickers",
                            {"category": "linear", "symbol": symbol.upper()})
        row = j["result"]["list"][0]
        now = time.time()
        return MarkPrice(self.name, symbol.upper(), now, now,
                         float(row["markPrice"]), index=float(row["indexPrice"]))

    async def get_klines(self, symbol: str, interval: str = "1m", limit: int = 100):
        j = await self._get("/v5/market/kline",
                            {"category": "linear", "symbol": symbol.upper(),
                             "interval": interval, "limit": limit})
        now = time.time()
        return [Kline(self.name, symbol.upper(), int(k[0]) / 1000, now, interval,
                      float(k[1]), float(k[2]), float(k[3]), float(k[4]),
                      float(k[5])) for k in j["result"]["list"]]
