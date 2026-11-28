"""Stage 4 — system builder: wire all 11 agents onto one bus.

The single place that assembles the full pipeline, so tests and the
Stage 8 runtime build the same system instead of each hand-rolling one:

    RADAR -> FLOW / LIQUIDITY / QUANT / MACRO / MEMORY
    FLOW + LIQUIDITY + QUANT -> HUNTER
    QUANT -> PREDICTOR -> ARBITER <- HUNTER / MACRO / MEMORY / LIQUIDITY
    HUNTER -> EVALUATOR -> ARBITER (Stage 5: evaluated candidates gate
    the decision when one exists for the tick)
    ARBITER -> SURVIVOR -> EXECUTION -> (fills / equity back to SURVIVOR)

Registration order is the pump's delivery order within a round; the
message flow itself is defined by topics, not by this list.
"""
from __future__ import annotations

from .arbiter_agent import ArbiterAgent
from .bus import MessageBus
from .evaluator import EvaluatorAgent
from .execution_agent import ExecutionAgent
from .flow import FlowAgent
from .hunter import HunterAgent
from .liquidity import LiquidityAgent
from .macro import MacroAgent, NoOpMacroProvider
from .memory import MemoryAgent
from .orchestrator import Orchestrator
from .predictor import PredictorAgent
from .quant import QuantAgent
from .radar import RadarAgent
from .survivor_agent import SurvivorAgent


def build_system(bus: MessageBus | None = None, store=None,
                 memory_db=None, macro_provider=None, symbol: str = "BTCUSDT",
                 warmup_labels: int = 500, horizons=None,
                 agent_timeout_s: float = 5.0) -> Orchestrator:
    """Build the orchestrator with all 11 agents registered.

    ``store`` (Stage 1 StateStore, optional) enables SURVIVOR risk-state
    persistence; without it SURVIVOR keeps risk state in memory only
    (tests that assert persistence pass one). ``memory_db`` is the
    MEMORY sqlite path (a tmp path in tests — never the production file).
    """
    orch = Orchestrator(bus or MessageBus())
    agents = [
        RadarAgent(timeout_s=agent_timeout_s),
        FlowAgent(timeout_s=agent_timeout_s),
        LiquidityAgent(timeout_s=agent_timeout_s),
        QuantAgent(symbol=symbol, warmup_labels=warmup_labels,
                   horizons=horizons, timeout_s=agent_timeout_s),
        MacroAgent(provider=macro_provider or NoOpMacroProvider(),
                   timeout_s=agent_timeout_s),
        MemoryAgent(db_path=memory_db, timeout_s=agent_timeout_s),
        HunterAgent(timeout_s=agent_timeout_s),
        EvaluatorAgent(timeout_s=agent_timeout_s),
        PredictorAgent(timeout_s=agent_timeout_s),
        ArbiterAgent(timeout_s=agent_timeout_s),
        SurvivorAgent(store=store, timeout_s=agent_timeout_s),
        ExecutionAgent(timeout_s=agent_timeout_s),
    ]
    for agent in agents:
        orch.register(agent)
    return orch
