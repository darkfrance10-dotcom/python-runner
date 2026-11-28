"""Exchange adapter base: one async interface for every venue (Part 6).

Design:
- Adapters are transport-agnostic: REST goes through an injectable
  ``rest_get(url, params)`` coroutine and WS through an injectable
  ``ws_connect(url)`` async context manager. Production defaults use
  aiohttp / websockets; unit tests inject fakes — no real network in tests.
- An adapter whose exchange is unreachable FAILS SOFT: REST methods raise
  ``AdapterUnavailable``, the WS stream ends (the supervisor marks the feed
  down and keeps the rest of the system running). Nothing here ever crashes
  the engine.
- PAPER ONLY: this layer is market-data read-only. No order-placement
  capability exists anywhere in ``predator/data/``.
"""
from __future__ import annotations

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

log = logging.getLogger("predator.data")


class AdapterUnavailable(Exception):
    """The exchange (or this method on it) is unreachable / unsupported.

    Raised by REST methods and used as the stream-termination signal when a
    WS cannot be (re)established. The supervisor treats it as "feed down",
    never as a fatal error.
    """


# ---------------------------------------------------------------- transports

async def default_rest_get(url: str, params: Optional[dict] = None) -> dict:
    """One-shot REST GET via aiohttp. Raises on non-2xx / network errors."""
    import aiohttp

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
        async with s.get(url, params=params) as r:
            if r.status != 200:
                body = (await r.text())[:200]
                raise AdapterUnavailable(f"REST {url} -> HTTP {r.status}: {body}")
            return await r.json()


class _WebsocketsConn:
    """Thin wrapper so the rest of the code only sees send/recv/close."""

    def __init__(self, ws):
        self._ws = ws

    async def send(self, msg: str) -> None:
        await self._ws.send(msg)

    async def recv(self) -> str:
        return await self._ws.recv()

    async def close(self) -> None:
        await self._ws.close()


@asynccontextmanager
async def default_ws_connect(url: str, **kw):
    """websockets.connect wrapped to yield a send/recv/close connection."""
    import websockets

    async with websockets.connect(url, open_timeout=10, ping_interval=20,
                                  ping_timeout=20, **kw) as ws:
        yield _WebsocketsConn(ws)


# ------------------------------------------------------------------- adapter

class ExchangeAdapter(ABC):
    """Common async interface every exchange adapter implements.

    ``symbols`` are canonical "BTCUSDT" style. Each adapter maps them to the
    venue's own instrument id (``to_exchange_symbol``) and back.
    """

    name: str = "base"
    market: str = "spot"  # "spot" | "perp"
    rest_base: str = ""
    ws_url: str = ""

    def __init__(self, symbols, *, rest_get=None, ws_connect=None):
        self.symbols = [s.upper() for s in symbols]
        self._rest_get = rest_get or default_rest_get
        self._ws_connect = ws_connect or default_ws_connect
        self.available = True       # False after a failed (re)connect / REST
        self.last_error: Optional[str] = None

    # ------------------------------------------------------------ symbols
    def to_exchange_symbol(self, symbol: str) -> str:
        return symbol.upper()

    def from_exchange_symbol(self, inst: str) -> str:
        return inst.upper()

    # --------------------------------------------------------------- REST
    async def _get(self, path: str, params: Optional[dict] = None) -> dict:
        """GET ``rest_base + path``; marks the adapter down on failure."""
        try:
            result = await self._rest_get(self.rest_base + path, params)
        except AdapterUnavailable as e:
            self.available = False
            self.last_error = str(e)
            raise
        except Exception as e:  # network errors of any kind: soft fail
            self.available = False
            self.last_error = f"{type(e).__name__}: {e}"
            raise AdapterUnavailable(self.last_error) from e
        self.available = True
        self.last_error = None
        return result

    async def get_funding(self, symbol: str):
        """Current funding rate. Raises AdapterUnavailable when unsupported."""
        raise AdapterUnavailable(f"{self.name}: funding not available")

    async def get_open_interest(self, symbol: str):
        raise AdapterUnavailable(f"{self.name}: open interest not available")

    async def get_mark_price(self, symbol: str):
        raise AdapterUnavailable(f"{self.name}: mark price not available")

    async def get_klines(self, symbol: str, interval: str = "1m", limit: int = 100):
        raise AdapterUnavailable(f"{self.name}: klines not available")

    async def get_liquidations(self, symbol: str, limit: int = 100):
        raise AdapterUnavailable(f"{self.name}: liquidations not available")

    # ----------------------------------------------------------------- WS
    @abstractmethod
    async def stream(self, symbol: str) -> AsyncIterator[object]:
        """Yield typed events for one symbol until the connection dies.

        On disconnect the generator simply ends (or raises
        AdapterUnavailable); the supervisor reconnects with backoff.
        """
        raise NotImplementedError

    async def _ws_messages(self, url: str, subscribe: Optional[dict]):
        """Yield raw WS messages: connect, subscribe, then pass through.

        A single place for the connect/subscribe handshake every adapter
        reuses; a failed handshake raises AdapterUnavailable (soft fail).
        """
        try:
            async with self._ws_connect(url) as ws:
                if subscribe is not None:
                    await ws.send(json.dumps(subscribe))
                while True:
                    yield await ws.recv()
        except asyncio.CancelledError:
            raise
        except AdapterUnavailable:
            raise
        except Exception as e:
            self.available = False
            self.last_error = f"{type(e).__name__}: {e}"
            raise AdapterUnavailable(self.last_error) from e
