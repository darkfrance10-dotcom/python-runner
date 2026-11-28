import asyncio, logging, os
from .config import CONFIG
from .engine import PredatorEngine
from .telegram_control import TelegramController

async def main():
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    engine=PredatorEngine(CONFIG)
    tasks=[asyncio.create_task(engine.run())]
    if CONFIG.telegram_token and CONFIG.telegram_users:
        tasks.append(asyncio.create_task(TelegramController(engine,CONFIG.telegram_token,CONFIG.telegram_users).run()))
    await asyncio.gather(*tasks)
if __name__=='__main__':
    try:asyncio.run(main())
    except KeyboardInterrupt:pass
