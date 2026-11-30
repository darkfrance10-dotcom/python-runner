"""Live PAPER runtime: feeds -> engine; state writer; Telegram; graceful shutdown. No order-placement code exists."""
from __future__ import annotations
import asyncio, json, logging, os, signal, time
from .config import Config
from .data.adapters import ADAPTERS
from .data.feed import FeedSupervisor
from .data.recorder import Recorder
from .engine import PredatorEngine
from .memory.store import Store

log = logging.getLogger("predator.live")


async def run_live(cfg: Config, record_path=None, with_telegram=True):
    os.makedirs(cfg.data_dir, exist_ok=True)
    store = Store(cfg.db_path); eng = PredatorEngine(cfg, store, model_dir=cfg.model_dir)
    queue: asyncio.Queue = asyncio.Queue(maxsize=50000); rec = Recorder(record_path) if record_path else None
    async def sink(ev):
        try: queue.put_nowait(ev)
        except asyncio.QueueFull:
            eng.dropped += 1; eng.quality.problem((ev["venue"], ev["symbol"]), ev["ts"], "drops"); eng.book_ok[ev["symbol"]] = False   # never silently lose data
    feeds = [FeedSupervisor(ADAPTERS[v](list(cfg.symbols), cfg.book_levels), sink, eng.quality, recorder=rec) for v in cfg.venues]
    tasks = [asyncio.create_task(f.run()) for f in feeds]
    async def worker():
        while not eng.shutdown_requested:
            try: ev = await asyncio.wait_for(queue.get(), timeout=1.0)
            except asyncio.TimeoutError: eng.advance(time.time()); continue
            try: eng.on_event(ev)
            except Exception: log.exception("event failure"); eng.alert("error", "event processing failure", level="ERROR")
    async def state_writer():
        while not eng.shutdown_requested:
            try:
                tmp = cfg.state_path + ".tmp"
                with open(tmp, "w") as f: json.dump(eng.snapshot(), f, default=str)
                os.replace(tmp, cfg.state_path)
            except Exception: log.exception("state write failed")
            await asyncio.sleep(1.0)
    tasks += [asyncio.create_task(worker()), asyncio.create_task(state_writer())]
    if with_telegram and cfg.telegram_token and cfg.telegram_users:
        from .ui.telegram import TelegramBot
        bot = TelegramBot(eng, cfg.telegram_token, cfg.telegram_users, audit_path=cfg.telegram_audit_path, rate_per_10s=cfg.telegram_rate_per_10s)
        tasks.append(asyncio.create_task(bot.run()))
    else: log.info("Telegram disabled (no token/users configured)")
    loop = asyncio.get_running_loop()
    for sg in (signal.SIGINT, signal.SIGTERM):
        try: loop.add_signal_handler(sg, lambda: setattr(eng, "shutdown_requested", True))
        except NotImplementedError: pass
    try:
        while not eng.shutdown_requested: await asyncio.sleep(0.5)
    finally:
        log.info("graceful shutdown: flattening simulated positions and flushing storage")
        eng.flatten_all(eng.last_ts, "shutdown")
        for f in feeds: f.stop()
        for t in tasks: t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if rec: rec.close()
        store.flush(); store.close()
    return 75 if eng.restart_requested else 0
