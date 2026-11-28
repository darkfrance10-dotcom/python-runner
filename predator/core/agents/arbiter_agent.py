"""Stage 4 — ARBITER agent (Part 4 / Part 8).

Central decision engine: upgrades the v0 ``core/arbiter.py`` ``decide()``
(net edge in bps) to decide BUY / SELL / WAIT / REJECT from:
- predictions (PREDICTOR consensus: tradeable flag, p_up, uncertainty,
  regime),
- opportunity quality (HUNTER candidates: detection type + raw score),
- expected net profitability (fees + spread from the latest LIQUIDITY
  state, via the v0 edge formula),
- market regime (STRESSED → REJECT),
- model uncertainty (consensus not tradeable → WAIT),
- macro context (a high-impact event inside the window → REJECT),
- memory base rates (a base rate that contradicts the direction weakens
  the edge — applied as a veto only when it is strongly contrary, < 0.35
  for an UP call / > 0.65 for a DOWN call, with ≥ 10 neighbours).

Emits ``decision`` with the action, the side, the edge in bps and EVERY
reason (a decision without reasons is a bug — the ledger in Stage 8 must
be able to replay why). REJECT is a hard blocker (regime / macro /
contradicting memory); WAIT is "no edge right now". A decision is data,
not an order: only SURVIVOR can turn it into an approved order.
"""
from __future__ import annotations

from ..arbiter import decide as decide_v0
from ..config import Config
from .base import Agent
from .messages import (TOPIC_CONSENSUS, TOPIC_DECISION, TOPIC_LIQUIDITY,
                       TOPIC_MACRO, TOPIC_MEMORY, TOPIC_OPPORTUNITY)

TP_BPS = 40.0
SL_BPS = 25.0


class ArbiterAgent(Agent):
    name = "arbiter"
    topics = (TOPIC_CONSENSUS, TOPIC_OPPORTUNITY, TOPIC_LIQUIDITY,
              TOPIC_MACRO, TOPIC_MEMORY)

    def __init__(self, bus=None, cfg: Config | None = None,
                 tp_bps: float = TP_BPS, sl_bps: float = SL_BPS, timeout_s: float = 5.0):
        super().__init__(bus, timeout_s=timeout_s)
        self.cfg = cfg or Config()
        self.tp_bps, self.sl_bps = tp_bps, sl_bps
        self._consensus: dict | None = None
        self._opportunities: list[dict] = []
        self._spread_bps: float = 2.0
        self._mid: float = 0.0
        self._macro: dict | None = None
        self._memory: dict | None = None
        self.last_decision: dict | None = None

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
        elif msg.topic == TOPIC_MACRO:
            self._macro = p
        elif msg.topic == TOPIC_MEMORY:
            self._memory = p

    # ------------------------------------------------------------ decision
    def _decide(self, msg) -> None:
        c = self._consensus or {}
        ts = float(c.get("ts", 0))
        reasons: list[str] = []
        action = "WAIT"
        edge = 0.0
        p_up = float(c.get("p_up", 0.5))

        # Hard blockers first (REJECT, not WAIT — the distinction matters
        # for the Stage 8 ledger: REJECT means "do not retry this tick's
        # setup", WAIT means "nothing to do yet").
        regime = c.get("regime") or ["UNKNOWN", 0.0]
        if regime[0] == "STRESSED":
            reasons.append("regime STRESSED")
            action = "REJECT"
        if self._macro and self._macro.get("available"):
            for ev in self._macro.get("events", []):
                if ev.get("impact") == "high":
                    reasons.append(f"macro high-impact event: {ev.get('title')}")
                    action = "REJECT"
                    break
        if not c.get("tradeable"):
            reasons.append(c.get("reason") or "no tradeable prediction")
            if action != "REJECT":
                action = "WAIT"
        if action in ("REJECT", "WAIT") and not c.get("tradeable"):
            self._emit(action, ts, p_up, edge, reasons, msg)
            return
        if action == "REJECT":
            self._emit(action, ts, p_up, edge, reasons, msg)
            return

        # Net edge via the v0 formula (fees + spread = cost).
        cost_bps = 2 * self.cfg.taker_fee * 1e4 + self._spread_bps
        act, edge = decide_v0(p_up, self.cfg, self.tp_bps, self.sl_bps, cost_bps)
        if act == "WAIT":
            reasons.append(f"no net edge (p_up={p_up:.3f}, edge={edge:.1f} bps, "
                           f"cost={cost_bps:.1f} bps)")
            self._emit("WAIT", ts, p_up, edge, reasons, msg)
            return

        # Memory contradiction veto (strong only, with enough neighbours).
        mem = self._memory
        if mem and mem.get("base_rate") is not None and mem.get("n_neighbours", 0) >= 10:
            br = mem["base_rate"]
            if act == "BUY" and br < 0.35:
                reasons.append(f"memory contradicts: base_rate {br:.2f} "
                               f"on {mem['n_neighbours']} neighbours")
                self._emit("REJECT", ts, p_up, edge, reasons, msg)
                return
            if act == "SELL" and br > 0.65:
                reasons.append(f"memory contradicts: base_rate {br:.2f} "
                               f"on {mem['n_neighbours']} neighbours")
                self._emit("REJECT", ts, p_up, edge, reasons, msg)
                return
        # Opportunity support (informational: a candidate that agrees with
        # the direction strengthens the record, one that disagrees does not
        # veto — HUNTER scores are raw, not probabilities).
        agreeing = [o for o in self._opportunities
                    if o.get("ts", 0) == c.get("ts")
                    and o.get("direction_hint") == ("UP" if act == "BUY" else "DOWN")]
        if agreeing:
            reasons.append(f"hunter agrees: {agreeing[0]['detection_type']} "
                           f"score {agreeing[0]['raw_score']}")
        else:
            reasons.append("no hunter candidate agrees this tick")
        reasons.append(f"edge {edge:.1f} bps at p_up={p_up:.3f} "
                       f"(horizon {c.get('chosen_horizon')})")
        self._emit(act, ts, p_up, edge, reasons, msg)

    def _emit(self, action, ts, p_up, edge, reasons, msg) -> None:
        decision = {"symbol": (self._consensus or {}).get("symbol", "BTCUSDT"),
                    "ts": ts, "action": action,
                    "side": 1 if action == "BUY" else -1 if action == "SELL" else 0,
                    "p_up": round(p_up, 3), "edge_bps": round(float(edge), 2),
                    "reasons": list(reasons),
                    "chosen_horizon": (self._consensus or {}).get("chosen_horizon"),
                    "uncertainty": (self._consensus or {}).get("uncertainty"),
                    "price_ref": self._mid}
        self.last_decision = decision
        self.emit(TOPIC_DECISION, decision, ts=ts,
                  correlation_id=msg.correlation_id)
