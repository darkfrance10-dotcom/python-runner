"""Live feed supervisor: websocket connect/reconnect, app-level heartbeats, snapshot bootstrap,
REST polling, duplicate/gap accounting, stale monitoring. Never fabricates or interpolates data.

`connect` and `fetch` are injectable so the supervisor is testable against a local fake server.
"""
from __future__ import annotations
import asyncio, json, logging, time

log = logging.getLogger("predator.feed")


async def _default_fetch(url, params):
    import requests
    def go():
        r = requests.get(url, params=params, timeout=10); r.raise_for_status(); return r.json()
    return await asyncio.to_thread(go)


class FeedSupervisor:
    def __init__(self, adapter, sink, quality, connect=None, fetch=None, now=time.time, recorder=None,
                 backoff=(1, 2, 4, 8, 15), stale_after=15.0):
        self.a = adapter; self.sink = sink; self.q = quality; self.now = now; self.rec = recorder
        self.connect = connect; self.fetch = fetch or _default_fetch; self.backoff = backoff; self.stale_after = stale_after
        self.running = True; self.connected = False; self.reconnects = 0; self.last_msg = 0.0; self.outage_since = None

    def stop(self): self.running = False

    async def _emit(self, ev):
        k = ev.get("kind"); key = (ev["venue"], ev["symbol"])
        if k == "dup": self.q.problem(key, ev["ts"], "dups"); return
        if k == "gap":
            self.q.problem(key, ev["ts"], "resyncs" if "desync" in ev.get("reason", "") else "gaps")
        else:
            self.q.msg(key, ev["ts"], k); self.q.latency(key, self.now(), ev["ts"])
        if self.rec: self.rec.write(ev)
        await self.sink(ev)

    async def _bootstrap_loop(self):
        while self.running and self.connected:
            for s in self.a.symbols:
                if self.a.needs_snapshot(s):
                    try:
                        url, params = self.a.snapshot_url(s); snap = await self.fetch(url, params)
                        for ev in self.a.apply_snapshot(s, snap, self.now()): await self._emit(ev)
                    except Exception as ex:
                        from .book import BookDesync
                        if isinstance(ex, BookDesync):
                            self.a.resync(s); self.q.problem((self.a.venue, s), self.now(), "resyncs")
                        log.warning("snapshot %s %s failed: %s", self.a.venue, s, ex)
            await asyncio.sleep(0.5)

    async def _poll_loop(self, interval, url, params, parser):
        while self.running:
            try:
                js = await self.fetch(url, params)
                for ev in parser(js, self.now()): await self._emit(ev)
            except Exception as ex:
                log.warning("poll %s failed: %s", url, ex)
            await asyncio.sleep(interval)

    async def _heartbeat_loop(self, ws):
        while self.running and self.connected:
            await asyncio.sleep(self.a.heartbeat_every)
            if self.a.heartbeat_msg is not None:
                try: await ws.send(self.a.heartbeat_msg)
                except Exception: return

    async def _watchdog(self, ws):
        while self.running and self.connected:
            await asyncio.sleep(1.0)
            if self.now() - self.last_msg > self.stale_after:
                log.error("%s: no messages for %.0fs, forcing reconnect", self.a.venue, self.now() - self.last_msg)
                await ws.close(); return

    async def run(self):
        if self.connect is None:
            import websockets
            self.connect = lambda url: websockets.connect(url, ping_interval=20, ping_timeout=20, max_queue=4096, max_size=2 ** 22)
        attempt = 0
        while self.running:
            tasks = []
            try:
                if hasattr(self.a, "start_all"): self.a.start_all()
                async with self.connect(self.a.url()) as ws:
                    self.connected = True; self.last_msg = self.now(); attempt = 0
                    if self.outage_since is not None: log.info("%s reconnected after %.1fs", self.a.venue, self.now() - self.outage_since)
                    self.outage_since = None
                    for m in self.a.subscribe_msgs(): await ws.send(m)
                    tasks = [asyncio.create_task(self._bootstrap_loop()), asyncio.create_task(self._heartbeat_loop(ws)),
                             asyncio.create_task(self._watchdog(ws))]
                    tasks += [asyncio.create_task(self._poll_loop(*p)) for p in self.a.rest_polls()]
                    async for raw in ws:
                        if not self.running: break
                        self.last_msg = self.now()
                        if raw in ("pong", b"pong"): continue
                        try: msg = json.loads(raw)
                        except Exception: self.q.problem((self.a.venue, "*"), self.now(), "bad_ts"); continue
                        if isinstance(msg, dict) and (msg.get("op") in ("pong", "subscribe") or msg.get("event") in ("subscribe", "error")):
                            if msg.get("event") == "error" or msg.get("success") is False: log.error("%s subscription error: %s", self.a.venue, msg)
                            continue
                        for ev in self.a.parse(msg, self.now()): await self._emit(ev)
            except asyncio.CancelledError:
                raise
            except Exception as ex:
                log.warning("%s feed error: %s", self.a.venue, ex)
            finally:
                self.connected = False
                for t in tasks: t.cancel()
            if not self.running: break
            if self.outage_since is None: self.outage_since = self.now()
            for s in self.a.symbols:  # all books are invalid after a disconnect
                self.q.problem((self.a.venue, s), self.now(), "resyncs")
                await self.sink({"kind": "gap", "venue": self.a.venue, "symbol": s, "ts": self.now(), "reason": "disconnect"})
            self.reconnects += 1
            await asyncio.sleep(self.backoff[min(attempt, len(self.backoff) - 1)]); attempt += 1
