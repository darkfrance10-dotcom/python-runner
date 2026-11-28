#!/usr/bin/env python3
"""Lanceur PROJECT PREDATOR pour la chaîne never-stop (GitHub Actions).

- Si les secrets Telegram sont absents, bascule sur le bot placeholder
  (bot.py, heartbeat) : la chaîne reste vivante sans spammer des runs
  qui mourraient en 2 secondes.
- Sinon : lance predator/main.py avec l'état durable dans state/predator/
  (committé en fin de run) et les ticks bruts dans /tmp (éphémère).
- Écrit un heartbeat toutes les 60 s dans state/bot_heartbeat.json
  (contrat BOT_CONTRACT.md) tant que le processus bot est vivant.
"""
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone

BASE = os.path.dirname(os.path.abspath(__file__))
HEARTBEAT = os.path.join(BASE, "state", "bot_heartbeat.json")


def heartbeat_loop(started_at, stop):
    while not stop.is_set():
        try:
            os.makedirs(os.path.dirname(HEARTBEAT), exist_ok=True)
            with open(HEARTBEAT, "w") as fh:
                json.dump(
                    {
                        "last_beat_utc": datetime.now(timezone.utc).isoformat(),
                        "uptime_seconds": round(time.time() - started_at),
                        "mode": "predator-paper",
                    },
                    fh,
                    indent=2,
                )
        except Exception:
            pass
        stop.wait(60)


def main() -> int:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    user_id = os.environ.get("TELEGRAM_AUTHORIZED_USER_ID", "")
    if not token or not user_id or user_id == "0":
        print("[predator-runner] Secrets Telegram absents — bascule sur le bot placeholder.", flush=True)
        print("[predator-runner] Ajouter TELEGRAM_BOT_TOKEN et TELEGRAM_AUTHORIZED_USER_ID", flush=True)
        print("[predator-runner] dans Settings → Secrets → Actions du repo.", flush=True)
        os.execv(sys.executable, [sys.executable, os.path.join(BASE, "bot.py")])
        return 0  # pragma: no cover
    os.environ.setdefault("PREDATOR_DATA_DIR", os.path.join(BASE, "state", "predator"))
    os.environ.setdefault("PREDATOR_RAW_DIR", "/tmp/predator-raw")
    os.environ.setdefault("TRADING_MODE", "PAPER")
    os.environ.setdefault("LIVE_TRADING_ENABLED", "False")
    sys.path.insert(0, os.path.join(BASE, "predator"))
    import main as predator_main  # noqa: E402

    stop = threading.Event()
    started_at = time.time()
    thread = threading.Thread(target=heartbeat_loop, args=(started_at, stop), daemon=True)
    thread.start()
    try:
        predator_main.main()
    finally:
        stop.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())
