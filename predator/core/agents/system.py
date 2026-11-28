"""Stage 4 — system builder: wire all 13 agents onto one bus.

The single place that assembles the full pipeline, so tests and the
Stage 8 runtime build the same system instead of each hand-rolling one:

    RADAR -> FLOW / LIQUIDITY / QUANT / MACRO / MEMORY
    FLOW + LIQUIDITY + QUANT -> HUNTER
    QUANT -> PREDICTOR -> ARBITER <- HUNTER / MACRO / MEMORY / LIQUIDITY
    HUNTER -> EVALUATOR -> ARBITER (Stage 5: evaluated candidates gate
    the decision when one exists for the tick)
    ARBITER -> SURVIVOR -> EXECUTION -> (fills / equity back to SURVIVOR)
    EXECUTION -> LOSS (Stage 9: every realized loss becomes a
    LossAnalysis; loss feedback reaches QUANT, the size guardrail
    reaches SURVIVOR)

Registration order is the pump's delivery order within a round; the
message flow itself is defined by topics, not by this list.

Stage 8: ``store`` (the Stage 1 versioned state store) is passed to
EVERY agent that owns persistent state, so a relay restart resumes
positions, working orders, ledger, budgets, halt state, learned state,
detector history and evaluator outcomes instead of re-warming from
zero. ``name`` namespaces the state rows (one namespace per runtime /
symbol). Without a store every agent keeps state in memory only, the
Stage 4–7 test contract.
"""
from __future__ import annotations

from ..config import Config
from .arbiter_agent import ArbiterAgent
from .bus import MessageBus
from .evaluator import EvaluatorAgent
from .execution_agent import ExecutionAgent
from .flow import FlowAgent
from .hunter import HunterAgent
from .liquidity import LiquidityAgent
from .loss_learning import LossAgent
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
                 agent_timeout_s: float = 5.0, cfg: Config | None = None,
                 name: str = "default") -> Orchestrator:
    """Build the orchestrator with all 11 agents registered.

    ``store`` (Stage 1 StateStore, optional) enables persistence for
    every stateful agent (SURVIVOR risk state, QUANT learned state,
    EXECUTION working orders + ledger, HUNTER detector history,
    EVALUATOR outcomes, MEMORY prev-mid, ARBITER positions, RADAR perps
    state, FLOW/LIQUIDITY rolling state); without it agents keep state
    in memory only (tests that assert persistence pass one).
    ``memory_db`` is the MEMORY sqlite path (a tmp path in tests — never
    the production file). ``name`` namespaces all state rows.
    """
    cfg = cfg or Config()
    orch = Orchestrator(bus or MessageBus())
    survivor = SurvivorAgent(cfg=cfg, store=store, name=name,
                             timeout_s=agent_timeout_s)
    loss = LossAgent(timeout_s=agent_timeout_s, store=store, name=name)
    # Stage 9 — the loss-streak size guardrail: SURVIVOR reads the
    # LOSS agent's multiplier (identically 1.0) at every decision.
    survivor.loss_source = loss
    agents = [
        RadarAgent(timeout_s=agent_timeout_s, store=store, name=name),
        FlowAgent(timeout_s=agent_timeout_s, store=store, name=name),
        LiquidityAgent(timeout_s=agent_timeout_s, store=store, name=name),
        QuantAgent(symbol=symbol, warmup_labels=warmup_labels,
                   horizons=horizons, timeout_s=agent_timeout_s,
                   store=store, name=name),
        MacroAgent(provider=macro_provider or NoOpMacroProvider(),
                   timeout_s=agent_timeout_s),
        MemoryAgent(db_path=memory_db, timeout_s=agent_timeout_s,
                    state_store=store, name=name),
        HunterAgent(timeout_s=agent_timeout_s, store=store, name=name),
        EvaluatorAgent(cfg=cfg, timeout_s=agent_timeout_s,
                       store=store, name=name),
        PredictorAgent(timeout_s=agent_timeout_s),
        ArbiterAgent(cfg=cfg, timeout_s=agent_timeout_s,
                     store=store, name=name),
        survivor,
        ExecutionAgent(cfg=cfg, timeout_s=agent_timeout_s,
                       store=store, name=name),
        loss,
    ]
    for agent in agents:
        orch.register(agent)
    return orch
