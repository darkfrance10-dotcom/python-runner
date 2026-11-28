"""PROJECT PREDATOR entry point (PAPER MODE ONLY). Live feed -> recorder -> engine; Telegram is an independent sidecar."""
import asyncio, logging, os, signal, sys
from config import load_config
from engine.portfolio import Portfolio
from engine.market_data import BinanceFeed, Recorder
from engine.trading_engine import TradingEngine
from risk.risk_manager import RiskManager
from telegram_ui.bot import PredatorBot
from telegram_ui.notifications import Notifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("predator")


async def amain():
    cfg = load_config()                       # raises unless PAPER mode
    if not cfg.telegram_token or not cfg.authorized_user_id:
        sys.exit("Set TELEGRAM_BOT_TOKEN and TELEGRAM_AUTHORIZED_USER_ID in .env")
    # Runner patch (python-runner) : l'état durable vit dans PREDATOR_DATA_DIR
    # (state/predator/ sur Actions, committé à chaque run) ; les ticks bruts
    # vont dans PREDATOR_RAW_DIR (éphémère, jamais committé — trop volumineux).
    data_dir = os.environ.get("PREDATOR_DATA_DIR", "data")
    raw_dir = os.environ.get("PREDATOR_RAW_DIR", os.path.join(data_dir, "raw"))
    os.makedirs(data_dir, exist_ok=True); os.makedirs("logs", exist_ok=True)
    env = os.environ
    symbols = [s.strip().upper() for s in env.get("SYMBOLS", "BTCUSDT,ETHUSDT").split(",")]
    pf = Portfolio(cfg.initial_capital, os.path.join(data_dir, "paper.db"))  # state survives restarts
    risk = RiskManager()
    notifier = Notifier()
    queue = asyncio.Queue(50000)
    rec = Recorder(raw_dir)
    feed = BinanceFeed(symbols, queue, env.get("BINANCE_SPOT_WS", "wss://data-stream.binance.vision/stream"),
                       env.get("BINANCE_FUTURES_WS", "wss://fstream.binance.com/stream"),
                       env.get("BINANCE_FUTURES_REST", "https://fapi.binance.com"), rec)
    eng = TradingEngine(pf, risk, symbols, notifier=notifier, data_ok=lambda: feed.healthy,
                        pred_db=os.path.join(data_dir, "predictions.db"),
                        model_dir=os.path.join(data_dir, "models"))
    bot = PredatorBot(cfg, eng)
    loop = asyncio.get_running_loop()
    for sg in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sg, lambda: eng.request_shutdown(False))
        except NotImplementedError:
            pass
    notifier.put(f"PROJECT PREDATOR started. MODE: PAPER (SIMULATED), equity ${pf.equity({}):,.2f}. Warming up: regime/model skill need data before any trade.")
    tasks = feed.tasks() + [asyncio.create_task(eng.run(queue)), asyncio.create_task(notifier.run(bot.send)),
                            asyncio.create_task(bot.run_forever())]
    await eng.stop_event.wait()
    log.info("shutting down")
    try:
        await asyncio.wait_for(bot.send("PROJECT PREDATOR shutting down gracefully (SIMULATED account state saved)."), 5)
    except Exception:
        pass
    bot.stopping = True
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    rec.close(); pf.db.commit()
    return eng.restart_requested


def main():
    restart = asyncio.run(amain())
    if restart:
        os.execv(sys.executable, [sys.executable] + sys.argv)       # clean re-exec; positions restored from SQLite


if __name__ == "__main__":
    main()
