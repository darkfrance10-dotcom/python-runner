"""Live Binance feed -> normalized Events, plus append-only recorder and replay source.

Reliability: reconnect with exponential backoff, staleness watchdog, never raises into the engine.
NOTE: built without network access to Binance; verify live with `python -m engine.market_data` (prints event counts).
"""
import asyncio, gzip, json, logging, os, time
from engine.events import Event

log = logging.getLogger("predator.data")


def parse_spot(msg, now):
    """Normalize a Binance combined-stream message. Returns Event or None."""
    st, d = msg.get("stream", ""), msg.get("data", {})
    if "@depth" in st:
        sym = st.split("@")[0].upper()
        bids = [(float(p), float(q)) for p, q in d.get("bids", d.get("b", []))]
        asks = [(float(p), float(q)) for p, q in d.get("asks", d.get("a", []))]
        if bids and asks:
            return Event(now, "book", sym, {"bids": bids, "asks": asks})
    elif "@aggTrade" in st:
        # m == True => buyer is maker => aggressor SOLD
        return Event(d["T"] / 1000, "trade", d["s"], {"p": float(d["p"]), "q": float(d["q"]), "sell": bool(d["m"])})
    return None


def parse_futures(msg, now):
    st, d = msg.get("stream", ""), msg.get("data", {})
    if "@markPrice" in st:
        return Event(d["E"] / 1000, "funding", d["s"], {"rate": float(d["r"]), "mark": float(d["p"]), "next": d["T"] / 1000})
    if "@forceOrder" in st:
        o = d["o"]  # side SELL => a long was liquidated
        return Event(o["T"] / 1000, "liq", o["s"], {"side": o["S"], "q": float(o["q"]), "p": float(o["ap"] or o["p"])})
    return None


class Recorder:
    """Append-only gzip JSONL, one file per UTC day. The dataset for all later research."""
    def __init__(self, root="data/raw"):
        self.root, self._f, self._day, self.n = root, None, None, 0
        os.makedirs(root, exist_ok=True)

    def write(self, ev: Event):
        day = time.strftime("%Y%m%d", time.gmtime(ev.ts))
        if day != self._day:
            self.close()
            self._f, self._day = gzip.open(os.path.join(self.root, f"{day}.jsonl.gz"), "at"), day
        self._f.write(ev.to_json() + "\n")
        self.n += 1
        if self.n % 500 == 0:
            self._f.flush()

    def close(self):
        if self._f:
            self._f.close()
            self._f = None


def replay(paths):
    """Yield Events from recorded files in order. Same objects the live feed produces."""
    for p in sorted(paths):
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt") as f:
            for line in f:
                yield Event.from_json(line)


class BinanceFeed:
    def __init__(self, symbols, queue: asyncio.Queue, spot_ws, fut_ws, fut_rest, recorder: Recorder = None, stale_s=15):
        self.symbols = [s.upper() for s in symbols]
        self.q, self.rec, self.stale_s = queue, recorder, stale_s
        self.spot_ws, self.fut_ws, self.fut_rest = spot_ws, fut_ws, fut_rest
        self.last_msg = {}      # stream group -> ts
        self.reconnects = 0
        self.healthy = False

    def _emit(self, ev):
        if ev is None:
            return
        if self.rec:
            self.rec.write(ev)
        try:
            self.q.put_nowait(ev)
        except asyncio.QueueFull:   # never block the socket; drop oldest signal of overload
            log.warning("event queue full, dropping event")

    async def _ws_loop(self, name, base, streams, parser):
        import websockets
        backoff = 1
        url = f"{base}?streams={'/'.join(streams)}"
        while True:
            try:
                async with websockets.connect(url, ping_interval=20, ping_timeout=20) as ws:
                    log.info("connected: %s", name)
                    backoff = 1
                    async for raw in ws:
                        self.last_msg[name] = time.time()
                        try:
                            self._emit(parser(json.loads(raw), time.time()))
                        except (KeyError, ValueError, TypeError) as e:
                            log.debug("bad msg %s: %s", name, e)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # network errors: reconnect
                self.reconnects += 1
                log.warning("%s disconnected (%s); retry in %ss", name, type(e).__name__, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)

    async def _oi_loop(self, every=15):
        import aiohttp
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
            while True:
                for sym in self.symbols:
                    try:
                        async with s.get(f"{self.fut_rest}/fapi/v1/openInterest", params={"symbol": sym}) as r:
                            j = await r.json()
                            self._emit(Event(j["time"] / 1000, "oi", sym, {"oi": float(j["openInterest"])}))
                    except Exception as e:
                        log.debug("oi poll failed %s: %s", sym, type(e).__name__)
                await asyncio.sleep(every)

    async def _watchdog(self):
        while True:
            await asyncio.sleep(5)
            spot = self.last_msg.get("spot", 0)
            self.healthy = time.time() - spot < self.stale_s
            if not self.healthy:
                log.warning("spot feed stale (> %ss)", self.stale_s)

    def tasks(self):
        low = [s.lower() for s in self.symbols]
        spot = [f"{s}@depth20@100ms" for s in low] + [f"{s}@aggTrade" for s in low]
        fut = [f"{s}@markPrice@1s" for s in low] + [f"{s}@forceOrder" for s in low]
        # Runner patch : un endpoint vide désactive le flux (ex. futures
        # géo-bloquées depuis les runners US — HTTP 451). Le bot tourne
        # alors en spot-only : le modèle OFI (100 % spot) reste actif.
        tasks = [asyncio.create_task(self._ws_loop("spot", self.spot_ws, spot, parse_spot))]
        if self.fut_ws:
            tasks.append(asyncio.create_task(self._ws_loop("futures", self.fut_ws, fut, parse_futures)))
        if self.fut_rest:
            tasks.append(asyncio.create_task(self._oi_loop()))
        tasks.append(asyncio.create_task(self._watchdog()))
        return tasks


async def _smoke():
    from config import load_config
    cfg_env = os.environ
    q = asyncio.Queue(10000)
    feed = BinanceFeed(cfg_env.get("SYMBOLS", "BTCUSDT").split(","), q,
                       cfg_env.get("BINANCE_SPOT_WS", "wss://data-stream.binance.vision/stream"),
                       cfg_env.get("BINANCE_FUTURES_WS", ""),
                       cfg_env.get("BINANCE_FUTURES_REST", ""), Recorder())
    ts = feed.tasks()
    counts = {}
    t0 = time.time()
    while time.time() - t0 < 20:
        try:
            ev = await asyncio.wait_for(q.get(), 5)
            counts[ev.kind] = counts.get(ev.kind, 0) + 1
        except asyncio.TimeoutError:
            break
    print("events in 20s:", counts, "reconnects:", feed.reconnects)
    for t in ts:
        t.cancel()


if __name__ == "__main__":
    asyncio.run(_smoke())
