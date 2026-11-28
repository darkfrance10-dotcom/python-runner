"""Test harness fixes (audit F-01 / F-16) — applies to the whole suite.

1. cwd-independence: ``predator/`` (the parent of this directory) is put on
   ``sys.path`` explicitly, so ``import config`` / ``import engine...`` work
   whether pytest runs from the repo root or from inside ``predator/``.
2. proxy-proof (audit F-01): bracketed-IPv6 ``no_proxy`` entries
   (``[::1]``, ``[fd8b:...]``) crash httpx URL parsing at ``PredatorBot``
   construction. No test in this suite needs a proxy (no real network in
   unit tests), so hostile proxy variables are neutralized at collection
   time — before any test module imports the Telegram stack.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROXY_VARS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
              "ALL_PROXY", "all_proxy", "no_proxy", "NO_PROXY")


def sanitize_proxy_env(env=None) -> list[str]:
    """Remove proxy env vars that can crash httpx (bracketed IPv6 entries).

    Returns the names removed. Called at import (collection time) and
    available to tests that deliberately set hostile vars first.
    """
    env = os.environ if env is None else env
    removed = []
    for name in PROXY_VARS:
        value = env.get(name)
        if value is not None and "[" in value:
            env.pop(name, None)
            removed.append(name)
    return removed


sanitize_proxy_env()
