"""Stage 6 — ARBITER agent (Part 4 / Part 8).

Central decision engine: the full Part 8 decision function BUY / SELL /
WAIT / REJECT, implemented pure in ``core/agents/decision.py``
(``decide_full``) and wired here to the bus. This agent consumes:

- predictions: PREDICTOR consensus (calibrated p_up, chosen horizon,
  all-horizons p_up, uncertainty, regime) + QUANT monitor trust state;
- opportunity quality: HUNTER candidates + EVALUATOR evaluations;
- expected net profitability: the evaluation's expected return, else the
  v0 edge formula (``core/arbiter.py`` ``decide``) — never a raw score;
- execution feasibility: the last snapshot book (walk-the-book for the
  intended size — a decision the book cannot absorb is REJECT);
- market regime: consensus regime + monitor per-regime skill;
- model uncertainty: horizon disagreement + monitor trust + MEMORY recall;
- portfolio exposure: positions tracked from EXECUTION fills + equity
  from ``account.equity`` (when unknown, the exposure check is deferred
  to SURVIVOR and recorded as such — SURVIVOR enforces it at approval).

Every decision carries its action, the intended size (or None when the
size is deferred to SURVIVOR), the ordered auditable reasons, the
evaluation + prediction snapshot it was based on (replayable), the
feasibility check and the missing-input list. REJECT is a hard blocker
(dead opportunity); WAIT means conditions may improve. A decision is
data, not an order: only SURVIVOR can turn it into an approved order.

BACKWARD COMPATIBILITY (Stage 4 contract, preserved): a consensus-only
decision with no candidate keeps the v0 behaviour — BUY when the v0 edge
clears, WAIT when it does not — with the unchecked items (book,
equity/positions) named in the reasons. The full Part 8 gates bind when
a candidate/evaluation is being decided.
"""
from __future__ import annotations

import json
import logging

from ..config import Config
from .base import Agent
from .decision import TP_BPS, SL_BPS, decide_full
from .messages import (TOPIC_CONSENSUS, TOPIC_DECISION, TOPIC_EQUITY,
                       TOPIC_EVALUATED, TOPIC_FILL, TOPIC_LIQUIDITY,
                       TOPIC_MACRO, TOPIC_MEMORY, TOPIC_MONITOR,
                       TOPIC_OPPORTUNITY, TOPIC_REGIME, TOPIC_SNAPSHOT)

log = logging.getLogger("predator.agents.arbiter")

ARBITER_STATE_VERSION = 1


def arbiter_state_name(name: str) -> str:
    return f"core_arbiter_{name}"


class ArbiterAgent(Agent):
    name = "arbiter"
    topics = (TOPIC_CONSENSUS, TOPIC_OPPORTUNITY, TOPIC_LIQUIDITY,
              TOPIC_MACRO, TOPIC_MEMORY, TOPIC_EVALUATED, TOPIC_SNAPSHOT,
              TOPIC_EQUITY, TOPIC_FILL, TOPIC_MONITOR, TOPIC_REGIME)

    def __init__(self, bus=None, cfg: Config | None = None,
                 tp_bps: float = TP_BPS, sl_bps: float = SL_BPS, timeout_s: float = 5.0,
                 store=None, name: str = "default"):
        super().__init__(bus, timeout_s=timeout_s)
        self.cfg = cfg or Config()
        self.tp_bps, self.sl_bps = tp_bps, sl_bps
        self.store = store
        self.state_name = arbiter_state_name(name)
        self._consensus: dict | None = None
        self._opportunities: list[dict] = []
        self._evaluations: dict = {}  # (symbol, ts, detection_type) -> evaluated
        self._spread_bps: float = 2.0
        self._mid: float = 0.0
        self._liquidity: dict | None = None
        self._book: dict | None = None
        self._macro: dict | None = None
        self._memory: dict | None = None
        self._monitor: dict | None = None
        self._regime_state: tuple | None = None
        self._equity: float | None = None
        # symbol -> (notional, open_ts): the tick the position opened on.
        # A re-decision for the SAME tick (an evaluation landing after
        # the first decision) must not see the position that first
        # decision opened as "already positioned" — the re-decision is a
        # refinement of the same setup, not a new trade. Positions
        # opened on EARLIER ticks do block (one position per symbol).
        self._positions: dict[str, tuple[float, float]] = {}
        self._positions_known = False
        self.last_decision: dict | None = None
        if store is not None:
            self._load()

    # ------------------------------------------------------------ persistence (Stage 8)
    def save(self, run_id: str = "") -> None:
        """Only the position view survives: every other cache is rebuilt
        from the next tick's messages. Without ``_positions`` a relayed
        ARBITER would not know a position opened before the restart and
        could decide a second BUY on the same symbol (SURVIVOR would
        still veto it on exposure — this is the advisory layer, but a
        relay must not change the decisions the system makes)."""
        if self.store is None:
            return
        self.store.save_state(
            self.state_name, ARBITER_STATE_VERSION,
            json.dumps({"version": ARBITER_STATE_VERSION,
                        "positions": {s: [n, ots]
                                      for s, (n, ots) in self._positions.items()},
                        "positions_known": self._positions_known}), run_id)

    def _load(self) -> None:
        rec = self.store.load_state(self.state_name,
                                    expected_version=ARBITER_STATE_VERSION)
        if rec is None:
            return
        try:
            d = rec.payload_json()
            if d.get("version") != ARBITER_STATE_VERSION:
                return
            self._positions = {s: (float(n), float(ots))
                               for s, (n, ots) in
                               (d.get("positions") or {}).items()}
            self._positions_known = bool(d.get("positions_known", False))
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            log.warning("arbiter: stored payload unusable (%s); starting fresh", e)

    async def stop(self) -> None:
        self.save()
        await super().stop()

    # ------------------------------------------------------------ inputs
    async def on_message(self, msg) -> None:
        p = msg.payload
        if msg.topic == TOPIC_CONSENSUS:
            self._consensus = p
            self.last_tick_ts = float(p["ts"])
            self._decide(msg)
        elif msg.topic == TOPIC_OPPORTUNITY:
            self._opportunities.append(p)
            self._opportunities = self._opportunities[-50:]
        elif msg.topic == TOPIC_LIQUIDITY:
            self._spread_bps = float(p.get("spread_bps", 2.0))
            self._mid = float(p.get("mid", 0.0))
            self._liquidity = {"symbol": p.get("symbol", "BTCUSDT"),
                               "ts": p.get("ts"),
                               "mid": self._mid,
                               "spread_bps": self._spread_bps,
                               "bid_depth": p.get("bid_depth"),
                               "ask_depth": p.get("ask_depth")}
        elif msg.topic == TOPIC_MACRO:
            self._macro = p
        elif msg.topic == TOPIC_MEMORY:
            self._memory = p
        elif msg.topic == TOPIC_MONITOR:
            self._monitor = p
        elif msg.topic == TOPIC_REGIME:
            reg = p.get("regime") or ["UNKNOWN", 0.0]
            self._regime_state = (str(reg[0]), float(reg[1]))
        elif msg.topic == TOPIC_SNAPSHOT:
            self._book = {"bids": [tuple(l) for l in p["bids"]],
                          "asks": [tuple(l) for l in p["asks"]],
                          "mid": float(p["mid"])}
            self.last_tick_ts = float(p["ts"])
        elif msg.topic == TOPIC_EQUITY:
            self._equity = float(p["equity"])
            # Equity alone does NOT make positions known: a position is
            # known only from a fill (TOPIC_FILL). has_position here is
            # a bool without a symbol/notional, so it cannot feed the
            # exposure check — SURVIVOR enforces exposure at approval.
        elif msg.topic == TOPIC_FILL:
            self._positions_known = True
            sym = str(p.get("symbol", "BTCUSDT"))
            if p.get("kind") == "open":
                # ``qty`` is the FILLED qty (Stage 7 fix). Repeated open
                # fills for one symbol (TWAP children, limit remainders)
                # accumulate into one notional; overwriting would
                # understate the exposure after the first child.
                add = abs(float(p["qty"]) * float(p["price"]))
                if sym in self._positions:
                    prev, ots = self._positions[sym]
                    self._positions[sym] = (prev + add, ots)
                else:
                    self._positions[sym] = (add, float(p.get("ts", 0.0)))
            elif p.get("kind") == "close":
                self._positions.pop(sym, None)
        elif msg.topic == TOPIC_EVALUATED:
            # Stage 5: an evaluation for a tick we already have a
            # consensus for re-runs the decision with the evaluated
            # probability / expected return.
            key = (p.get("symbol"), p.get("ts"), p.get("detection_type"))
            self._evaluations[key] = p
            if self._consensus and self._consensus.get("ts") == p.get("ts"):
                self._decide(msg)

    # ------------------------------------------------------------ decision
    def _decide(self, msg) -> None:
        c = self._consensus or {}
        ts = float(c.get("ts", 0))
        symbol = c.get("symbol") or "BTCUSDT"
        # The candidate + evaluation for this tick (if any): the candidate
        # whose detection_type matches an evaluation for this ts/symbol,
        # else the latest candidate for this ts/symbol, else None.
        candidate = None
        evaluation = None
        cands = [o for o in self._opportunities
                 if o.get("ts") == c.get("ts") and o.get("symbol") == symbol]
        if cands:
            candidate = cands[-1]
            evaluation = self._evaluations.get(
                (symbol, c.get("ts"), candidate.get("detection_type")))
        if evaluation is None:
            for (sym, ets, _dtype), ev in self._evaluations.items():
                if ets == c.get("ts") and sym == symbol:
                    evaluation = ev
                    break
        liquidity = self._liquidity
        # Exposure input: positions opened on EARLIER ticks only. A
        # position opened on THIS tick is the consequence of this setup's
        # own first decision (the re-decision after an evaluation lands)
        # and must not block the re-decision as "already positioned".
        positions = None
        if self._positions_known:
            positions = {s: n for s, (n, ots) in self._positions.items()
                         if ots < ts}
        decision = decide_full(
            self._consensus, candidate=candidate, evaluation=evaluation,
            liquidity=liquidity, book=self._book,
            regime=self._regime_state, monitor=self._monitor,
            memory=self._memory, macro=self._macro,
            positions=positions,
            equity=self._equity, cfg=self.cfg,
            tp_bps=self.tp_bps, sl_bps=self.sl_bps)
        self.last_decision = decision
        self.emit(TOPIC_DECISION, decision, ts=ts,
                  correlation_id=msg.correlation_id)
