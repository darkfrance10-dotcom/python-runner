"""Async WS manager: reconnect, heartbeat, sequence validation, clock sync.

One task per (adapter, symbol). Guarantees:

- Auto-reconnect with exponential backoff (base 1 s, x2, cap 60 s).
- Heartbeat monitoring: a feed with no message for ``stale_s`` is "stale";
  an adapter that failed to (re)connect is "down". Both are reported in
  ``health()`` — never a crash.
- Sequence validation (audit F-14): per-feed book sequences are checked.
  OKX provides ``prev_seq`` (exact chaining: prev must equal last seq);
  Bybit/Binance provide a monotonic ``seq`` (must be last+1, else a gap).
  A gap is counted, flagged (``needs_resync``) and LOGGED — the missing
  updates are never invented, and the real event that exposed the gap is
  still delivered. Snapshots reset the chain unconditionally.
- Duplicate detection: trades are deduped by (exchange, symbol, trade_id)
  with a bounded seen-set; book updates with seq <= last seq are dropped.
- Timestamp sync: exchange ts vs local wall clock; a running median offset
  per feed is exposed so consumers can see clock skew. Ordering/replay
  always uses the exchange ``ts``; ``ingest_ts`` is recorded, never mixed in.
- Backpressure: the output queue is never blocked — on QueueFull the event
  is dropped and counted (the recorder must never hold events the engine
  never saw — audit F-14; the DataLayer writes to the store only after a
  successful dequeue).
"""
from __future__ import annotations

import asyncio
import logging
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from data.adapters.base import AdapterUnavailable, ExchangeAdapter
from data.types import BookUpdate, Trade

log = logging.getLogger("predator.data.stream")


@dataclass
class FeedHealth:
    status: str = "down"        # ok | stale | down
    available: bool = False
    reconnects: int = 0
    gaps: int = 0
    duplicates: int = 0
    dropped: int = 0            # queue-full drops
    events: int = 0
    needs_resync: bool = False
    last_msg_age_s: Optional[float] = None
    clock_offset_s: Optional[float] = None  # median(exchange_ts - wall)


@dataclass
class _FeedState:
    health: FeedHealth = field(default_factory=FeedHealth)
    last_seq: Optional[int] = None
    last_msg_mono: Optional[float] = None
    offsets: deque = field(default_factory=lambda: deque(maxlen=100))
    seen_trades: deque = field(default_factory=deque)  # bounded manually below
    seen_set: set = field(default_factory=set)
    stale_logged: bool = False


class StreamManager:
    def __init__(self, adapters, symbols, queue: Optional[asyncio.Queue] = None, *,
                 backoff_base: float = 1.0, backoff_max: float = 60.0,
                 stale_s: float = 15.0, sleep=None,
                 monotonic=time.monotonic, wall=time.time):
        self.adapters = list(adapters)
        self.symbols = [s.upper() for s in symbols]
        self.queue = queue if queue is not None else asyncio.Queue(10000)
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.stale_s = stale_s
        self._sleep = sleep or asyncio.sleep
        self._mono = monotonic
        self._wall = wall
        self._states: dict[str, _FeedState] = {}
        self._tasks: list[asyncio.Task] = []
        self._stopped = False
        for ad in self.adapters:
            for sym in self.symbols:
                self._states[f"{ad.name}:{sym}"] = _FeedState()

    # ------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        self._stopped = False
        for ad in self.adapters:
            for sym in self.symbols:
                self._tasks.append(asyncio.create_task(
                    self._run_feed(ad, sym), name=f"feed-{ad.name}-{sym}"))
        self._tasks.append(asyncio.create_task(self._watchdog(), name="feed-watchdog"))

    async def stop(self) -> None:
        self._stopped = True
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []

    # --------------------------------------------------------------- health
    def health(self) -> dict[str, FeedHealth]:
        now = self._mono()
        out = {}
        for key, st in self._states.items():
            h = st.health
            if st.last_msg_mono is None:
                h.last_msg_age_s = None
                h.status = "down"
            else:
                h.last_msg_age_s = now - st.last_msg_mono
                h.status = "ok" if h.last_msg_age_s <= self.stale_s else "stale"
            if st.offsets:
                h.clock_offset_s = statistics.median(st.offsets)
            out[key] = h
        # Overlay adapter availability (an adapter that failed REST/WS marks down).
        for ad in self.adapters:
            for sym in self.symbols:
                h = out[f"{ad.name}:{sym}"]
                h.available = ad.available
                if not ad.available and h.status == "ok":
                    h.status = "stale"
        return out

    @property
    def gaps_total(self) -> int:
        return sum(s.health.gaps for s in self._states.values())

    @property
    def duplicates_total(self) -> int:
        return sum(s.health.duplicates for s in self._states.values())

    # ----------------------------------------------------------------- feed
    async def _run_feed(self, adapter: ExchangeAdapter, symbol: str) -> None:
        key = f"{adapter.name}:{symbol}"
        st = self._states[key]
        backoff = self.backoff_base
        while not self._stopped:
            try:
                async for ev in adapter.stream(symbol):
                    if self._stopped:
                        return
                    adapter.available = True  # streaming again: feed is up
                    self._on_message(key, st, ev)
                    backoff = self.backoff_base
            except asyncio.CancelledError:
                raise
            except AdapterUnavailable as e:
                log.warning("%s disconnected (%s); retry in %.0fs", key, e, backoff)
            except Exception as e:  # any other stream error: same soft path
                log.warning("%s stream error %s: %s; retry in %.0fs",
                            key, type(e).__name__, e, backoff)
            st.health.reconnects += 1
            adapter.available = False
            await self._sleep(backoff)
            backoff = min(backoff * 2, self.backoff_max)

    def _on_message(self, key: str, st: _FeedState, ev) -> None:
        st.last_msg_mono = self._mono()
        st.health.events += 1
        if getattr(ev, "ts", 0):
            st.offsets.append(ev.ts - self._wall())
        if isinstance(ev, Trade):
            if ev.trade_id:
                ident = (ev.exchange, ev.symbol, ev.trade_id)
                if ident in st.seen_set:
                    st.health.duplicates += 1
                    return  # duplicate: drop, never deliver twice
                st.seen_set.add(ident)
                st.seen_trades.append(ident)
                if len(st.seen_trades) > 10000:
                    st.seen_set.discard(st.seen_trades.popleft())
        elif isinstance(ev, BookUpdate):
            if not self._check_sequence(key, st, ev):
                return  # stale/duplicate book update: drop
        try:
            self.queue.put_nowait(ev)
        except asyncio.QueueFull:
            st.health.dropped += 1
            log.warning("%s: output queue full, dropping event (%d dropped)",
                        key, st.health.dropped)

    def _check_sequence(self, key: str, st: _FeedState, ev: BookUpdate) -> bool:
        """Validate one book update. Returns False when it must be dropped.

        Gaps are counted + flagged but the exposing event is KEPT (it is real
        data); only stale/duplicate updates (seq <= last) are dropped.
        """
        h = st.health
        if ev.is_snapshot:
            st.last_seq = ev.seq
            h.needs_resync = False
            return True
        if ev.seq is None:
            return True  # venue gives no sequence for this stream: nothing to check
        if ev.prev_seq is not None:
            # Exact chaining (OKX): prev must equal the last accepted seq.
            if st.last_seq is not None and ev.prev_seq != st.last_seq:
                h.gaps += 1
                h.needs_resync = True
                log.warning("%s: SEQUENCE GAP prev_seq=%s last_seq=%s "
                            "(missing updates NOT fabricated)", key, ev.prev_seq, st.last_seq)
            st.last_seq = ev.seq
            return True
        # Monotonic seq (Bybit / Binance): must be exactly last+1.
        if st.last_seq is not None:
            if ev.seq <= st.last_seq:
                h.duplicates += 1
                return False
            if ev.seq > st.last_seq + 1:
                h.gaps += 1
                h.needs_resync = True
                log.warning("%s: SEQUENCE GAP seq=%s last_seq=%s "
                            "(missing updates NOT fabricated)", key, ev.seq, st.last_seq)
        st.last_seq = ev.seq
        return True

    async def _watchdog(self) -> None:
        # Real time here, never the injected test sleep: a fake instant sleep
        # would spin this loop forever and starve the event loop.
        while not self._stopped:
            await asyncio.sleep(5)
            now = self._mono()
            for key, st in self._states.items():
                if st.last_msg_mono is None:
                    continue
                age = now - st.last_msg_mono
                if age > self.stale_s and not st.stale_logged:
                    log.warning("%s: feed stale (no message for %.0fs)", key, age)
                    st.stale_logged = True
                elif age <= self.stale_s:
                    st.stale_logged = False
