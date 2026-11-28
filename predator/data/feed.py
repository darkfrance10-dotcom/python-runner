"""DataLayer supervisor: the v2 entry point for market data (Part 6/18).

Builds the adapter set (OKX perps primary, Bybit WS-only secondary,
Binance Vision spot anchor), runs the StreamManager, and fans events out
to two places — in order, per event:

1. the raw store (written only AFTER a successful dequeue, so the
   recording is exactly what the engine saw — audit F-14 fix), then
2. the public ``events()`` async generator the v2 engine consumes.

Graceful degradation (MISSION constraint 3 / Part 18): the layer starts
and serves data with ANY subset of feeds — including zero. If all perps
sources are down, spot still flows; if everything is down, ``events()``
simply yields nothing and ``health()`` says so. Starting the layer never
raises because a source is missing.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Optional

from data.adapters import DEFAULT_ADAPTERS
from data.store import RawStore
from data.stream import StreamManager

log = logging.getLogger("predator.data.feed")

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")


class DataLayer:
    def __init__(self, symbols=SYMBOLS, adapters=None, raw_root=None,
                 store: Optional[RawStore] = None, queue_maxsize: int = 10000):
        self.symbols = [s.upper() for s in symbols]
        if adapters is None:
            adapters = [cls(self.symbols) for cls in DEFAULT_ADAPTERS]
        self.adapters = list(adapters)
        self.store = store if store is not None else RawStore(root=raw_root)
        self._in_q: asyncio.Queue = asyncio.Queue(queue_maxsize)
        self._out_q: asyncio.Queue = asyncio.Queue(queue_maxsize)
        self.manager = StreamManager(self.adapters, self.symbols, queue=self._in_q)
        self._consumer_task: Optional[asyncio.Task] = None
        self._running = False

    # ------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        """Start all feeds. Never raises because a source is missing."""
        self._running = True
        await self.manager.start()
        self._consumer_task = asyncio.create_task(self._consume(), name="data-consumer")
        up = [a.name for a in self.adapters if a.available]
        log.info("data layer started: symbols=%s adapters=%s", self.symbols, up)

    async def stop(self) -> None:
        self._running = False
        await self.manager.stop()
        if self._consumer_task:
            self._consumer_task.cancel()
            await asyncio.gather(self._consumer_task, return_exceptions=True)
        self.store.close()

    async def _consume(self) -> None:
        """Dequeue -> record -> forward. Store write happens after dequeue."""
        while self._running:
            try:
                ev = await self._in_q.get()
            except asyncio.CancelledError:
                return
            self.store.write(ev)
            try:
                self._out_q.put_nowait(ev)
            except asyncio.QueueFull:
                log.warning("data layer output queue full, dropping event")

    # ------------------------------------------------------------------ API
    async def events(self):
        """Async generator of typed events (the v2 engine consumes this)."""
        while self._running:
            try:
                yield await asyncio.wait_for(self._out_q.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue

    def health(self) -> dict:
        """Per-feed health + store counters."""
        return {
            "feeds": {k: vars(v) for k, v in self.manager.health().items()},
            "store": {"written": self.store.written, "dropped": self.store.dropped},
        }
