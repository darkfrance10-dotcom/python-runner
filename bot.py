#!/usr/bin/env python3
"""Point d'entrée du bot — C'EST CE FICHIER QUE L'AGENT REMPLACE.

Contrat (voir BOT_CONTRACT.md) :
- tourne en boucle jusqu'à SIGTERM/SIGINT (c'est host.py qui décide de la
  durée de vie : max ~5 h 40 par run, puis relance par le workflow).
- écrit un heartbeat toutes les 60 s dans state/bot_heartbeat.json.
- AUCUN secret en dur : tout passe par os.environ (Secrets GitHub).
- ne jamais tourner en boucle vide : chaque passage doit faire un vrai
  travail (ou dormir en attendant la prochaine échéance).

Version actuelle : PLACEHOLDER — heartbeat seul, en attendant le bot
que l'agent de Zod écrit. Le remplacer par le vrai bot, même interface.
"""
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone

BASE = os.path.dirname(os.path.abspath(__file__))
STATE_DIR = os.path.join(BASE, "state")
HEARTBEAT = os.path.join(STATE_DIR, "bot_heartbeat.json")

STOP = False


def _handle(signum, frame):
    global STOP
    print(f"[bot] signal {signum} reçu, arrêt propre...", flush=True)
    STOP = True


signal.signal(signal.SIGTERM, _handle)
signal.signal(signal.SIGINT, _handle)


def trade_loop(n: int) -> None:
    """UN PASSAGE DE TRAVAIL DU BOT. L'agent remplace ce corps."""
    print(f"[bot] passage {n} à {datetime.now(timezone.utc).isoformat()} (placeholder)", flush=True)


def heartbeat(n: int, started_at: float) -> None:
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(HEARTBEAT, "w") as fh:
        json.dump(
            {
                "run": n,
                "last_beat_utc": datetime.now(timezone.utc).isoformat(),
                "uptime_seconds": round(time.time() - started_at),
                "mode": "placeholder",
            },
            fh,
            indent=2,
        )


def main() -> int:
    started_at = time.time()
    n = 0
    print("[bot] démarré (placeholder — en attente du vrai bot)", flush=True)
    while not STOP:
        n += 1
        try:
            trade_loop(n)
        except Exception as exc:  # un passage en échec ne tue pas le bot
            print(f"[bot] erreur passage {n} : {exc!r}", flush=True)
        heartbeat(n, started_at)
        deadline = time.time() + 60
        while not STOP and time.time() < deadline:
            time.sleep(1)
    heartbeat(n, started_at)
    print("[bot] arrêt propre.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
