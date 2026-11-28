#!/usr/bin/env python3
"""Lanceur v1.1 : exécute `python -m predator` depuis predator-v11/ en
sous-processus, en relayant SIGTERM/SIGINT. Utilisé par host.py (BOT_CMD),
qui supervise et relance en cas de crash. PAPER only (le garde-fou est
dans predator-v11/predator/config.py).
"""
import os
import signal
import subprocess
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
V11 = os.path.join(BASE, "predator-v11")


def main() -> int:
    proc = subprocess.Popen([sys.executable, "-u", "-m", "predator"], cwd=V11)

    def fwd(sig, _frm):
        if proc.poll() is None:
            proc.send_signal(sig)

    signal.signal(signal.SIGTERM, fwd)
    signal.signal(signal.SIGINT, fwd)
    return proc.wait()


if __name__ == "__main__":
    sys.exit(main())
