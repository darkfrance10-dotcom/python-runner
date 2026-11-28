"""Stage 4 — MACRO agent (Part 4).

Economic events + external market context. CONSTRAINT (mission): no API
keys, no fabricated events. The provider interface is pluggable; this
stage ships two providers and NO real calendar feed (that integration is
explicitly later work — see the module docstring in ``macro.py``):

- ``NoOpMacroProvider`` (default): reports ``available=False`` and zero
  events, always. The agent's payload says so explicitly
  (``provider: "noop", n_events: 0, note: "no macro data"``) — an
  explicit "no macro data" state, never a silent empty list that could
  be mistaken for "no events today".
- ``FileMacroProvider(path)``: reads an events JSONL file if present
  (one event per line: ``{"ts": <epoch>, "title": ..., "impact":
  "high"|"medium"|"low", "currency": ...}``). Malformed lines are skipped
  and counted. Events come ONLY from that file — nothing is invented, and
  a missing file behaves exactly like the no-op provider.

The agent republishes the current event window on every snapshot it sees
(events with ``ts`` within ``window_s`` after the tick), so ARBITER can
veto into a high-impact event without polling anything.
"""
from __future__ import annotations

import json
from pathlib import Path

from .base import Agent
from .messages import TOPIC_MACRO, TOPIC_SNAPSHOT

IMPACTS = ("high", "medium", "low")


class MacroProvider:
    """Pluggable source of macro events. ``events()`` returns a list of
    dicts with at least ``ts`` (epoch seconds), ``title`` and ``impact``."""
    name = "base"

    def events(self) -> list[dict]:
        return []

    @property
    def available(self) -> bool:
        return False


class NoOpMacroProvider(MacroProvider):
    """Explicit 'no macro data' state. Never returns an event."""
    name = "noop"


class FileMacroProvider(MacroProvider):
    """Reads macro events from a JSONL file. The file is the ONLY source —
    nothing is invented, nothing is fetched. A missing file = no events
    (``available`` stays False) and the agent says so."""
    name = "file"

    def __init__(self, path):
        self.path = Path(path)
        self._events: list[dict] | None = None
        self.skipped_lines = 0

    @property
    def available(self) -> bool:
        return self.path.exists()

    def events(self) -> list[dict]:
        if self._events is not None:
            return list(self._events)
        self._events, self.skipped_lines = [], 0
        if not self.path.exists():
            return []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
                if not isinstance(ev, dict) or "ts" not in ev or "title" not in ev:
                    raise ValueError("event needs ts + title")
                ev = dict(ev)
                ev["impact"] = ev.get("impact", "low")
                if ev["impact"] not in IMPACTS:
                    ev["impact"] = "low"
                self._events.append(ev)
            except (ValueError, TypeError):
                self.skipped_lines += 1
        self._events.sort(key=lambda e: e["ts"])
        return list(self._events)


class MacroAgent(Agent):
    name = "macro"
    topics = (TOPIC_SNAPSHOT,)

    def __init__(self, bus=None, provider: MacroProvider | None = None,
                 window_s: float = 3600.0, timeout_s: float = 5.0):
        super().__init__(bus, timeout_s=timeout_s)
        self.provider = provider or NoOpMacroProvider()
        self.window_s = window_s
        self.last_payload: dict | None = None

    async def on_message(self, msg) -> None:
        if msg.topic != TOPIC_SNAPSHOT:
            return
        ts = float(msg.payload["ts"])
        upcoming = [e for e in self.provider.events()
                    if ts <= float(e["ts"]) <= ts + self.window_s]
        payload = {"symbol": msg.payload["symbol"], "ts": ts,
                   "provider": self.provider.name,
                   "available": self.provider.available,
                   "n_events": len(upcoming), "events": upcoming,
                   "note": ("" if self.provider.available
                            else "no macro data: no provider configured")}
        self.last_payload = payload
        self.last_tick_ts = ts
        self.emit(TOPIC_MACRO, payload, ts=ts,
                  correlation_id=msg.correlation_id)
