"""Stage 4 — async orchestrator (Part 4).

Runs agents concurrently: each agent's ``on_message`` is delivered with a
per-agent timeout (``agent.timeout_s``), so one slow agent never blocks the
loop — a timeout is counted as that agent's error and the message is
dropped for it, while every other agent still receives it. Delivery is
pumped to quiescence: ``step(tick)`` feeds one tick to RADAR, then drains
the bus until no subscriber queue holds a message (bounded rounds, so a
chatty agent cannot loop forever).

``step()`` is the deterministic, testable unit: one tick in, all
consequential messages delivered. ``run()`` is the long-lived loop around
it (ticks supplied by the caller / Stage 8 runtime). Shutdown cancels
in-flight work and calls every agent's ``stop()``.
"""
from __future__ import annotations

import asyncio
import logging
import time

from .base import Agent
from .bus import MessageBus

log = logging.getLogger("predator.agents.orchestrator")


class Orchestrator:
    def __init__(self, bus: MessageBus | None = None, max_pump_rounds: int = 25):
        self.bus = bus or MessageBus()
        self.agents: list[Agent] = []
        self.by_name: dict[str, Agent] = {}
        self.max_pump_rounds = max_pump_rounds
        self.steps = 0
        self._running = False

    def register(self, agent: Agent) -> Agent:
        agent.attach(self.bus)
        self.agents.append(agent)
        self.by_name[agent.name] = agent
        return agent

    def radar(self):
        return self.by_name.get("radar")

    async def start(self) -> None:
        await asyncio.gather(*(a.start() for a in self.agents))
        self._running = True

    async def stop(self) -> None:
        self._running = False
        await asyncio.gather(*(a.stop() for a in self.agents),
                             return_exceptions=True)

    async def _deliver(self, agent: Agent, msg) -> None:
        """One message to one agent, bounded by that agent's timeout."""
        try:
            await asyncio.wait_for(agent.handle(msg), timeout=agent.timeout_s)
        except asyncio.TimeoutError:
            agent.errors += 1
            agent.last_error = f"timeout after {agent.timeout_s}s on {msg.topic}"
            log.warning("%s timed out on %s (message dropped for it)",
                        agent.name, msg.topic)

    async def pump(self) -> int:
        """Deliver all queued messages to quiescence (bounded rounds).
        Returns the number of messages delivered."""
        delivered = 0
        for _ in range(self.max_pump_rounds):
            work = []
            for agent in self.agents:
                for topic, q in agent._queues.items():
                    while True:
                        try:
                            msg = q.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        work.append((agent, msg))
            if not work:
                return delivered
            # Concurrent delivery: agents run in parallel, each with its
            # own timeout — a slow agent delays nobody else.
            await asyncio.gather(*(self._deliver(a, m) for a, m in work))
            delivered += len(work)
        log.warning("pump hit max rounds (%d); bus may still hold messages",
                    self.max_pump_rounds)
        return delivered

    async def step(self, tick, symbol: str = "BTCUSDT") -> dict:
        """One tick through the whole system: RADAR ingests, then the bus
        drains. Returns per-step counts (messages delivered, bus drops)."""
        t0 = time.perf_counter()
        r = self.radar()
        if r is not None:
            r.ingest_tick(tick, symbol=symbol)
        delivered = await self.pump()
        self.steps += 1
        return {"step": self.steps, "delivered": delivered,
                "bus_dropped": self.bus.dropped,
                "step_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

    async def run(self, tick_source, symbol: str = "BTCUSDT"):
        """Long-lived loop over an async iterable of ticks. Stops when the
        source ends or ``stop()`` is called. The Stage 8 runtime owns the
        tick source; this method is the harness for it."""
        await self.start()
        try:
            async for tick in tick_source:
                if not self._running:
                    break
                await self.step(tick, symbol=symbol)
        finally:
            await self.stop()

    def health(self) -> dict:
        return {"steps": self.steps, "running": self._running,
                "bus": self.bus.stats(),
                "agents": {a.name: a.health() for a in self.agents}}
