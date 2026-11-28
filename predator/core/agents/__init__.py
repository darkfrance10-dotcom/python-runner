"""Stage 4 — multi-agent architecture (Part 4).

Quantitative modules, NOT LLM conversations: specialized modules, async
computation, structured messages, clearly defined interfaces. Built on top
of the existing decision path (core LPI -> Arbiter v0 -> Survivor ->
execution) — no big-bang cutover.

PACKAGE LOCATION (decision, recorded): ``predator/core/agents/`` rather
than a top-level ``predator/agents/``. The agents wrap the core decision
path and share its imports (``..lpi``, ``..horizons``, ``..survivor``,
``..execution``); living inside the ``core`` package keeps those relative
imports short and puts the agents in the same namespace as the code they
wrap. A top-level ``predator/agents/`` would also collide with the v1
flat-module layout rule from Stage 2 (the shadowing trap: same import
string resolving differently by cwd). The Stage 0 audit's §6.1 sketch
said ``agents/``; this placement is the same module set, nested one level
deeper for the import reason above.

Agent inventory (13):
- RADAR       ``radar.py``          market snapshots + feed health
- HUNTER      ``hunter.py``         opportunity candidates (14 detection types, Stage 5)
- EVALUATOR   ``evaluator.py``      per-candidate evaluation (Stage 5)
  (``evaluation.py`` = the pure evaluation logic it wraps)
- FLOW        ``flow.py``           OFI / Hawkes excitation
- LIQUIDITY   ``liquidity.py``      book depth / replenishment / concentration
- QUANT       ``quant.py``          multi-horizon engine + monitors + regime
- MACRO       ``macro.py``          pluggable events (NoOp + file providers)
- MEMORY      ``memory.py``         SQLite pattern store + base rates
- PREDICTOR   ``predictor.py``      tradeable-horizon selection / consensus
- EXECUTION   ``execution_agent.py`` paper fills (SURVIVOR-approved only)
- ARBITER     ``arbiter_agent.py``  BUY / SELL / WAIT / REJECT + reasons
- SURVIVOR    ``survivor_agent.py`` absolute veto + persisted risk state
- LOSS        ``loss_learning.py``  loss analysis + monitoring + safe updates
  (Stage 9; ``../loss_analysis.py`` = the pure logic it wraps)

Framework: ``messages.py`` (AgentMessage + topic vocabulary),
``bus.py`` (bounded pub/sub with counted drops), ``base.py`` (Agent),
``orchestrator.py`` (concurrent delivery, per-agent timeouts, pump).

Stage 6 (Part 8) pure modules wrapped by ARBITER / SURVIVOR:
``decision.py`` (the full BUY/SELL/WAIT/REJECT function),
``../sizing.py`` + ``../correlation.py`` (position sizing and
correlation-adjusted exposure — pure core modules, so ``core/survivor.py``
can use them without an agents->core import cycle).
"""
from .arbiter_agent import ArbiterAgent
from .base import Agent
from .bus import MessageBus
from .decision import decide_full
from .detectors import DETECTION_TYPES, DETECTOR_SPECS, DetectorEngine
from .evaluation import Evaluator, OutcomeStore, execution_cost_bps, reliability
from .evaluator import EvaluatorAgent
from .execution_agent import ExecutionAgent
from .flow import FlowAgent
from .hunter import HunterAgent
from .liquidity import LiquidityAgent
from .loss_learning import LossAgent
from .macro import (FileMacroProvider, MacroAgent, MacroProvider,
                    NoOpMacroProvider)
from .memory import MemoryAgent, MemoryStore
from .messages import (TOPIC_APPROVED, TOPIC_RISK_CONTROL, TOPIC_VETO,
                       AgentMessage, new_message)
from .orchestrator import Orchestrator
from .predictor import PredictorAgent
from .quant import QuantAgent
from .radar import RadarAgent
from .survivor_agent import SurvivorAgent, survivor_state_name
from .system import build_system

__all__ = ["Agent", "MessageBus", "Orchestrator", "AgentMessage",
           "new_message", "TOPIC_APPROVED", "TOPIC_VETO", "TOPIC_RISK_CONTROL",
           "RadarAgent", "HunterAgent", "EvaluatorAgent", "Evaluator",
           "OutcomeStore", "DetectorEngine", "DETECTION_TYPES",
           "DETECTOR_SPECS", "execution_cost_bps", "reliability",
           "FlowAgent", "LiquidityAgent",
           "QuantAgent", "MacroAgent", "NoOpMacroProvider",
           "FileMacroProvider", "MacroProvider",
           "MemoryAgent", "MemoryStore", "PredictorAgent",
           "ExecutionAgent", "ArbiterAgent", "SurvivorAgent",
           "LossAgent",
           "survivor_state_name", "build_system", "decide_full"]
