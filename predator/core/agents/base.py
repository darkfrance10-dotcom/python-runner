"""Stage 4 — Agent base class (Part 4).

Every agent is a quantitative module with the same interface:
- ``topics``: the bus topics it consumes (class attribute).
- ``async on_message(msg)``: handle one typed message (must never raise —
  the orchestrator counts the error, but the base also guards).
- ``async tick()``: optional periodic work (default: no-op).
- ``health()``: status + latency + error counters for the orchestrator.

Agents never touch each other's state. They communicate only through the
bus and read persisted state only through the state store. Latency is
measured per ``on_message`` call (wall clock, diagnostics only).
"""
from __future__ import annotations

import asyncio
import logging
import time

from .bus import MessageBus
from .messages import AgentMessage, new_message

log = logging.getLogger("predator.agents")


class Agent:
    name: str = "agent"
    topics: tuple = ()

    def __init__(self, bus: MessageBus | None = None, timeout_s: float = 5.0):
        self.bus = bus
        self.timeout_s = timeout_s
        self._queues: dict[str, asyncio.Queue] = {}
        self.messages_processed = 0
        self.errors = 0
        self.last_error: str = ""
        self.last_latency_ms: float = 0.0
        self.last_tick_ts: float = 0.0
        self.started = False
        if bus is not None:
            self.attach(bus)

    def attach(self, bus: MessageBus) -> None:
        """Subscribe to this agent's topics on ``bus``."""
        self.bus = bus
        for topic in self.topics:
            self._queues[topic] = bus.subscribe(topic, self.name)

    def emit(self, topic: str, payload: dict, ts: float = 0.0,
             correlation_id: str = "") -> AgentMessage:
        """Publish a typed message. Raises if the agent has no bus."""
        if self.bus is None:
            raise RuntimeError(f"{self.name}: no bus attached")
        msg = new_message(self.name, topic, payload, ts=ts,
                          correlation_id=correlation_id)
        self.bus.publish(msg)
        return msg

    async def on_message(self, msg: AgentMessage) -> None:
        """Handle one message. Subclasses override; the base is a no-op."""
        return None

    async def handle(self, msg: AgentMessage) -> None:
        """Orchestrator entry point: timed, error-counted ``on_message``."""
        t0 = time.perf_counter()
        try:
            await self.on_message(msg)
            self.messages_processed += 1
        except Exception as e:  # noqa: BLE001 — one bad message never kills the agent
            self.errors += 1
            self.last_error = repr(e)
            log.exception("%s failed on %s", self.name, msg.topic)
        finally:
            self.last_latency_ms = (time.perf_counter() - t0) * 1000.0

    async def tick(self) -> None:
        """Periodic work (default: none). Called by the orchestrator loop."""
        return None

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.started = False

    def health(self) -> dict:
        return {"name": self.name, "started": self.started,
                "status": "error" if self.errors else "ok",
                "messages_processed": self.messages_processed,
                "errors": self.errors, "last_error": self.last_error,
                "last_latency_ms": round(self.last_latency_ms, 2),
                "last_tick_ts": self.last_tick_ts,
                "topics": list(self.topics)}
