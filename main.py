#!/usr/bin/env python3
"""Worker Python longue durée pour GitHub Actions (repo public = illimité).

Remplace run_once() par ton propre travail. Contraintes du runner :
- le job est tué à 6 h : on s'arrête proprement à 5 h 45 (MAX_RUN_SECONDS).
- la machine est effacée à chaque run : l'état durable vit dans
  state/heartbeat.json, committé par le workflow en fin de job.
- pas de secret en dur : utilise os.environ (GitHub Secrets).
"""
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone

MAX_RUN_SECONDS = min(int(os.environ.get("MAX_MINUTES", "345")), 345) * 60  # 5 h 45 max, sous le cap 6 h du job
HEARTBEAT_EVERY = 60                   # secondes
STATE_FILE = os.path.join(os.path.dirname(__file__), "state", "heartbeat.json")

STOP = False


def _handle_stop(signum, frame):
    global STOP
    print(f"[worker] signal {signum} reçu, arrêt propre...", flush=True)
    STOP = True


signal.signal(signal.SIGTERM, _handle_stop)
signal.signal(signal.SIGINT, _handle_stop)


def run_once(n: int) -> None:
    """TON SCRIPT VA ICI. Exemple : un passage de travail."""
    print(f"[worker] passage {n} à {datetime.now(timezone.utc).isoformat()}", flush=True)
    # Exemple : requests.get(...), calcul, écriture de résultats...


def heartbeat(n: int, started_at: float) -> None:
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    data = {
        "run": n,
        "last_beat_utc": datetime.now(timezone.utc).isoformat(),
        "uptime_seconds": round(time.time() - started_at),
        "max_run_seconds": MAX_RUN_SECONDS,
    }
    with open(STATE_FILE, "w") as fh:
        json.dump(data, fh, indent=2)
    print(f"[worker] heartbeat {n} — uptime {data['uptime_seconds']} s", flush=True)


def main() -> int:
    started_at = time.time()
    n = 0
    print(f"[worker] démarré, arrêt prévu à {MAX_RUN_SECONDS // 60} min", flush=True)
    while not STOP and (time.time() - started_at) < MAX_RUN_SECONDS:
        n += 1
        try:
            run_once(n)
        except Exception as exc:  # ne jamais tuer le run sur une erreur passage
            print(f"[worker] erreur passage {n} : {exc!r}", flush=True)
        heartbeat(n, started_at)
        deadline = time.time() + HEARTBEAT_EVERY
        while not STOP and time.time() < deadline:
            time.sleep(1)
    heartbeat(n, started_at)
    print("[worker] arrêt propre, le cron relancera dans la foulée.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
