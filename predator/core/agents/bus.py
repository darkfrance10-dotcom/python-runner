"""Stage 4 — message bus (Part 4).

Pub/sub over bounded asyncio queues. Backpressure is explicit: every
subscriber queue has a max size; a publish to a full queue DROPS the
message for that subscriber and counts it (``dropped``) instead of
blocking the publisher — a slow consumer must never stall the tick loop.
Drops are visible in ``stats()`` and in the orchestrator log, never silent.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict

from .messages import AgentMessage


class MessageBus:
    def __init__(self, maxsize: int = 1000):
        self.maxsize = maxsize
        # topic -> list[(agent_name, queue)]
        self._subs: dict[str, list] = defaultdict(list)
        self.published = 0
        self.dropped = 0

    def subscribe(self, topic: str, agent_name: str) -> asyncio.Queue:
        """Return the (bounded) queue this agent reads ``topic`` from."""
        q: asyncio.Queue = asyncio.Queue(maxsize=self.maxsize)
        self._subs[topic].append((agent_name, q))
        return q

    def unsubscribe(self, topic: str, agent_name: str) -> None:
        self._subs[topic] = [(n, q) for n, q in self._subs.get(topic, [])
                             if n != agent_name]

    def publish(self, msg: AgentMessage) -> int:
        """Deliver to every subscriber of ``msg.topic`` (non-blocking).
        Returns the number of subscribers the message reached; drops to a
        full queue are counted in ``self.dropped``."""
        if not isinstance(msg, AgentMessage):
            raise TypeError("bus only carries AgentMessage")
        delivered = 0
        for _name, q in self._subs.get(msg.topic, []):
            try:
                q.put_nowait(msg)
                delivered += 1
            except asyncio.QueueFull:
                self.dropped += 1
        self.published += 1
        return delivered

    def subscriber_count(self, topic: str) -> int:
        return len(self._subs.get(topic, []))

    def stats(self) -> dict:
        return {"published": self.published, "dropped": self.dropped,
                "topics": {t: len(v) for t, v in self._subs.items()}}
