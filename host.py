#!/usr/bin/env python3
"""Superviseur du bot — relance bot.py en cas de crash, arrêt propre en
fin de run pour laisser le workflow enchaîner le run suivant.

Env :
  RUN_MINUTES : durée max du run en minutes (défaut 340 = 5 h 40,
                sous le cap 6 h du job GitHub Actions).
  BOT_CMD     : commande du bot (défaut "python -u bot.py").
"""
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

BASE = os.path.dirname(os.path.abspath(__file__))
# Chemin du heartbeat : surchargeable (la chaîne v1.1 écrit le sien dans
# state/predator-v11/ pour ne pas écraser celui de la v1).
HEARTBEAT = os.environ.get(
    "HOST_HEARTBEAT", os.path.join(BASE, "state", "host_heartbeat.json")
)
RUN_MINUTES = min(int(os.environ.get("RUN_MINUTES", "340")), 345)
BOT_CMD = os.environ.get("BOT_CMD", "python3 -u bot.py").split()
STOP_AFTER = RUN_MINUTES * 60


def heartbeat(started_at, restarts):
    os.makedirs(os.path.dirname(HEARTBEAT), exist_ok=True)
    with open(HEARTBEAT, "w") as fh:
        json.dump(
            {
                "last_beat_utc": datetime.now(timezone.utc).isoformat(),
                "uptime_seconds": round(time.time() - started_at),
                "run_minutes": RUN_MINUTES,
                "restarts": restarts,
            },
            fh,
            indent=2,
        )


def main() -> int:
    started_at = time.time()
    restarts = 0
    backoff = 5
    print(f"[host] superviseur démarré, arrêt prévu à {RUN_MINUTES} min", flush=True)
    proc = None
    while True:
        elapsed = time.time() - started_at
        if elapsed >= STOP_AFTER:
            print("[host] fin de run — arrêt propre du bot.", flush=True)
            break
        if proc is None or proc.poll() is not None:
            if proc is not None:
                print(f"[host] bot sorti (code {proc.returncode}), relance...", flush=True)
                restarts += 1
                time.sleep(min(backoff, 60))
                backoff *= 2
            else:
                print("[host] lancement du bot...", flush=True)
            try:
                proc = subprocess.Popen(BOT_CMD, cwd=BASE)
            except Exception as exc:
                print(f"[host] lancement impossible ({exc!r}), nouvel essai...", flush=True)
                restarts += 1
                time.sleep(min(backoff, 60))
                backoff *= 2
                proc = None
                continue
            backoff = 5
        heartbeat(started_at, restarts)
        time.sleep(5)
    if proc is not None and proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            print("[host] bot sourd au SIGTERM — SIGKILL.", flush=True)
            proc.kill()
            proc.wait()
    heartbeat(started_at, restarts)
    print(f"[host] arrêt propre après {restarts} relance(s).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
