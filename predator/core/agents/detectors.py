"""Stage 5 — HUNTER detection layer: the full Part 5 taxonomy (Part 5).

Fourteen detection types. Every detector states, in ``DETECTOR_SPECS``,
its definition, its thresholds/parameters, the inputs it needs, and what
happens when an input is missing. A detector whose inputs have never been
seen is reported UNAVAILABLE by ``DetectorEngine.status()`` — it is never
silently skipped and no input is ever fabricated:

- OI / liquidation / funding / divergence detectors need perps data.
  Perps come from OKX only (Stage 1 probe: Bybit REST is 403'd from US
  runners and Bybit has no public liquidation WS topic for linear
  contracts; OKX carries funding, OI, mark price and liquidations).
  Until an OI / funding / liquidation / mark event has actually arrived
  (via RADAR snapshots, which carry the perps summary), the corresponding
  detectors report unavailable with that reason.
- Cross-exchange needs >= 2 venues live with a book each (BookUpdate
  events from >= 2 exchanges, carried in the snapshot ``venues`` map).
  One venue is not an inefficiency — it is a missing input.
- LIQUIDITY true cancel tracking (Stage 4 deferral): the Stage 1 typed
  events carry L2 book updates, NOT individual order add/cancel messages
  — no public OKX/Bybit WS topic exposes per-order add/cancel events for
  these instruments. A true per-order cancel count is therefore NOT
  measurable from the available data. The honest approximation is the
  ``depth_delta_proxy`` / ``cancel_proxy`` from LIQUIDITY (net depth
  change minus traded volume — labelled a proxy everywhere it appears),
  and ``order_book_anomaly`` uses it as one of three anomaly legs. This
  is recorded as a limitation, not hidden behind a precise-sounding
  number. See DEVELOPMENT_STATUS.md Stage 5.

Detectors run ONLY on typed Stage 1 events / RADAR snapshots / FLOW +
LIQUIDITY agent outputs via the bus — no new untyped channels. Every
detection carries a ``raw_score`` in [0, 1]: a detection STRENGTH, never
a probability of success (Part 5: high model score != high probability
of success — calibration is the evaluation layer's job, Stage 5b).

Cooldown: a detector fires at most once per ``cooldown_ticks`` per
symbol, so a persistent condition emits one candidate, not one per tick.
"""
from __future__ import annotations

import math
import statistics
from collections import deque

from ..lpi import EWZ, HawkesFlow

# ---------------------------------------------------------------------------
# The taxonomy (Part 5, verbatim order)
# ---------------------------------------------------------------------------
LIQUIDITY_IMBALANCE = "liquidity_imbalance"
ABSORPTION = "absorption"
FLOW_ACCELERATION = "aggressive_flow_acceleration"
LIQUIDATION_CASCADE = "liquidation_cascade"
OI_CHANGE = "unusual_oi_change"
FUNDING_DISLOCATION = "funding_dislocation"
SPOT_PERP_DIVERGENCE = "spot_perp_divergence"
CROSS_EXCHANGE = "cross_exchange_inefficiency"
VOLATILITY_TRANSITION = "volatility_transition"
ORDER_BOOK_ANOMALY = "order_book_anomaly"
STATISTICAL_DEVIATION = "statistical_deviation"
MOMENTUM_EXHAUSTION = "momentum_exhaustion"
SHORT_TERM_DISLOCATION = "short_term_dislocation"
REGIME_CHANGE = "emerging_regime_change"

DETECTION_TYPES = (
    LIQUIDITY_IMBALANCE, ABSORPTION, FLOW_ACCELERATION, LIQUIDATION_CASCADE,
    OI_CHANGE, FUNDING_DISLOCATION, SPOT_PERP_DIVERGENCE, CROSS_EXCHANGE,
    VOLATILITY_TRANSITION, ORDER_BOOK_ANOMALY, STATISTICAL_DEVIATION,
    MOMENTUM_EXHAUSTION, SHORT_TERM_DISLOCATION, REGIME_CHANGE,
)

DETECTOR_SPECS = {
    LIQUIDITY_IMBALANCE: {
        "definition": "Top-of-book one-sidedness: |bid-ask depth imbalance| "
                      "beyond threshold with enough depth on the heavy side.",
        "thresholds": {"imb_threshold": 0.6, "min_depth": 1.0},
        "inputs": ["snapshot book (bids/asks)"],
        "direction": "toward the heavy side (bid-heavy -> UP).",
        "missing_input": "no book yet -> unavailable (no snapshot seen)."},
    ABSORPTION: {
        "definition": "Large aggressive flow (|flow_z| >= 2 over a 5-tick "
                      "window) with almost no price move (|ret_5| < 3 bps) "
                      "while the book replenishes (>= half the traded volume "
                      "refilled): the aggressive side is being absorbed.",
        "thresholds": {"flow_z": 2.0, "max_move_bps": 3.0,
                       "replenishment_ratio": 0.5},
        "inputs": ["snapshot (mid, buy/sell vol)", "flow.metrics",
                   "liquidity.state replenishment"],
        "direction": "opposite the absorbed flow (absorbed buys -> DOWN).",
        "missing_input": "no flow or no liquidity state yet -> unavailable."},
    FLOW_ACCELERATION: {
        "definition": "Hawkes buy/sell intensity ratio accelerating: "
                      "|change in log intensity ratio| beyond threshold in "
                      "one tick (a burst of aggressive flow).",
        "thresholds": {"accel_threshold": 0.5},
        "inputs": ["flow.metrics acceleration (or snapshot buy/sell vol)"],
        "direction": "sign of the acceleration (buy burst -> UP).",
        "missing_input": "no flow yet -> unavailable."},
    LIQUIDATION_CASCADE: {
        "definition": "A burst of forced liquidations: signed liquidation "
                      "flow z-score |liq_flow| >= 2 with non-zero liquidation "
                      "notional this tick (long liquidations = forced selling).",
        "thresholds": {"liq_flow_z": 2.0},
        "inputs": ["perps liquidation events (OKX only)"],
        "direction": "long liquidations -> DOWN, short liquidations -> UP.",
        "missing_input": "no liquidation event ever seen -> UNAVAILABLE "
                         "(OKX is the only liquidation source; Bybit has no "
                         "liquidation WS topic for linear contracts)."},
    OI_CHANGE: {
        "definition": "Unusual open-interest change: |z-score of log OI "
                      "change| >= 2.5 between consecutive OI observations.",
        "thresholds": {"oi_chg_z": 2.5},
        "inputs": ["perps open interest (OKX only)"],
        "direction": "continuation of the recent move (rising OI in the "
                     "direction of the move = new positions).",
        "missing_input": "no OI observation ever seen -> UNAVAILABLE "
                         "(OKX only; Bybit OI has no public WS topic and "
                         "its REST is 403'd from US runners)."},
    FUNDING_DISLOCATION: {
        "definition": "Funding-rate dislocation: |funding z-score| >= 2.5 "
                      "(the perp is crowded one way).",
        "thresholds": {"funding_z": 2.5},
        "inputs": ["perps funding rate (OKX only)"],
        "direction": "reversion: extreme positive funding (crowded longs) "
                     "-> DOWN, extreme negative -> UP.",
        "missing_input": "no funding observation ever seen -> UNAVAILABLE "
                         "(OKX only)."},
    SPOT_PERP_DIVERGENCE: {
        "definition": "Spot/perp divergence: |divergence z-score| >= 2.5 "
                      "or |mark - spot| >= 20 bps.",
        "thresholds": {"div_z": 2.5, "div_bps": 20.0},
        "inputs": ["perps mark price (OKX) + spot mid (Vision book)"],
        "direction": "convergence via spot: mark above spot -> UP "
                     "(spot catches up), mark below spot -> DOWN.",
        "missing_input": "no mark price ever seen -> UNAVAILABLE."},
    CROSS_EXCHANGE: {
        "definition": "Cross-exchange inefficiency: the same symbol's mid "
                      "differs by >= 10 bps between two live venues.",
        "thresholds": {"spread_bps": 10.0},
        "inputs": ["books from >= 2 exchanges"],
        "direction": "toward the venue median: cheapest venue -> UP, "
                     "most expensive venue -> DOWN.",
        "missing_input": "fewer than 2 venues live -> UNAVAILABLE "
                         "(one venue is a missing input, not an inefficiency)."},
    VOLATILITY_TRANSITION: {
        "definition": "Volatility regime shift: 20-tick realized vol >= "
                      "2.5x the vol of the preceding 60 ticks.",
        "thresholds": {"vol_ratio": 2.5, "window": 20, "baseline": 60},
        "inputs": ["snapshot mid history (>= 80 ticks)"],
        "direction": "direction of the recent 5-tick move (the transition "
                     "itself is directionless; the hint is the move).",
        "missing_input": "fewer than 80 ticks of history -> not ready."},
    ORDER_BOOK_ANOMALY: {
        "definition": "Book anomaly: spread >= max(5 bps, 3x its 20-tick "
                      "median) OR best-level share >= 0.7 OR cancel proxy "
                      ">= half of total depth (mass cancels — PROXY, see "
                      "module docstring: true per-order cancels are not "
                      "observable from L2 book updates).",
        "thresholds": {"spread_mult": 3.0, "min_spread_bps": 5.0,
                       "top_share": 0.7, "cancel_ratio": 0.5},
        "inputs": ["snapshot book + liquidity.state (spread, top share, "
                   "cancel_proxy)"],
        "direction": "imbalance direction when |imb| >= 0.3, else the "
                     "last 1-tick return direction.",
        "missing_input": "no book yet -> unavailable."},
    STATISTICAL_DEVIATION: {
        "definition": "Mean-reversion deviation: mid >= 3 standard "
                      "deviations from its 60-tick mean.",
        "thresholds": {"z": 3.0, "window": 60},
        "inputs": ["snapshot mid history (>= 60 ticks)"],
        "direction": "opposite the deviation (reversion).",
        "missing_input": "fewer than 60 ticks of history -> not ready."},
    MOMENTUM_EXHAUSTION: {
        "definition": "Momentum exhaustion: a >= 25 bps 20-tick move whose "
                      "flow is now decelerating against it (|accel| >= 0.3, "
                      "sign opposite the move) while the book imbalance has "
                      "flipped against the move.",
        "thresholds": {"ret_20_bps": 25.0, "accel": 0.3},
        "inputs": ["snapshot mid history (>= 20 ticks)", "flow.metrics",
                   "liquidity.state imbalance"],
        "direction": "opposite the exhausted move.",
        "missing_input": "no flow or no liquidity state yet -> unavailable."},
    SHORT_TERM_DISLOCATION: {
        "definition": "Short-term dislocation: a single-tick jump >= 4x the "
                      "30-tick return standard deviation with no flow "
                      "support (|flow_z| < 1) — a price jump the flow did "
                      "not cause, expected to fade.",
        "thresholds": {"jump_sigma": 4.0, "window": 30, "max_flow_z": 1.0},
        "inputs": ["snapshot mid history (>= 30 ticks)", "flow"],
        "direction": "opposite the jump (fade).",
        "missing_input": "fewer than 30 ticks of history -> not ready."},
    REGIME_CHANGE: {
        "definition": "Emerging regime change: the HMM/vol regime name "
                      "changes (e.g. QUIET -> ACTIVE, any -> STRESSED) with "
                      "confidence >= 0.5.",
        "thresholds": {"min_confidence": 0.5},
        "inputs": ["regime.state"],
        "direction": "direction of the recent 5-tick move.",
        "missing_input": "no regime state ever seen -> UNAVAILABLE."},
}


def _bps(x: float) -> float:
    return x * 1e4


class _SymbolState:
    """Rolling per-symbol state for the detectors (bounded deques)."""

    def __init__(self):
        self.mids: deque = deque(maxlen=120)
        self.rets: deque = deque(maxlen=120)      # 1-tick log returns
        self.spreads: deque = deque(maxlen=40)    # spread_bps history
        self.flows: deque = deque(maxlen=10)      # net flow per tick
        self.liq_hist: deque = deque(maxlen=20)   # signed liq notional/tick
        self.hawkes = HawkesFlow()
        self.flow_z_norm = EWZ()
        self.flow_z = 0.0
        self.accel = 0.0
        self.prev_ratio = None
        self.imbalance = 0.0
        self.bid_depth = 0.0
        self.ask_depth = 0.0
        self.top_bid_share = 0.0
        self.top_ask_share = 0.0
        self.spread_bps = 0.0
        self.replenishment = 0.0
        self.cancel_proxy = 0.0
        self.depth_delta_proxy = 0.0
        self.seen_snapshot = False
        self.seen_flow = False
        self.seen_liquidity = False
        self.seen_regime = False
        self.perps_seen: set = set()   # {"funding","oi","liq","mark"}
        self.perps: dict = {}
        self.venues: dict = {}         # exchange -> mid
        self.regime: tuple = ("UNKNOWN", 0.0)
        self.prev_regime: tuple | None = None
        self.last_ts: float = 0.0


class DetectorEngine:
    """Pure detection layer: feed it typed payloads, get detections.

    No bus, no I/O — the HUNTER agent is a thin wrapper around this, and
    the tests drive it directly. ``status(symbol)`` reports, per detector,
    whether it can currently run and why not.
    """

    def __init__(self, imb_threshold: float = 0.6, accel_threshold: float = 0.5,
                 min_depth: float = 1.0, cooldown_ticks: int = 10):
        self.imb_threshold = imb_threshold
        self.accel_threshold = accel_threshold
        self.min_depth = min_depth
        self.cooldown_ticks = cooldown_ticks
        self._states: dict[str, _SymbolState] = {}
        self._last_fire: dict[tuple, float] = {}

    # ------------------------------------------------------------ state (Stage 8)
    def state_dict(self) -> dict:
        """All rolling detector state (bounded deques + cooldown clocks),
        so a relay restart resumes detection mid-history instead of
        re-warming 120 ticks of mids / returns / spreads."""
        states = {}
        for sym, st in self._states.items():
            states[sym] = {
                "mids": list(st.mids), "rets": list(st.rets),
                "spreads": list(st.spreads), "flows": list(st.flows),
                "liq_hist": list(st.liq_hist),
                "hawkes": st.hawkes.state_dict(),
                "flow_z_norm": st.flow_z_norm.state_dict(),
                "flow_z": st.flow_z, "accel": st.accel,
                "prev_ratio": st.prev_ratio,
                "imbalance": st.imbalance, "bid_depth": st.bid_depth,
                "ask_depth": st.ask_depth,
                "top_bid_share": st.top_bid_share,
                "top_ask_share": st.top_ask_share,
                "spread_bps": st.spread_bps,
                "replenishment": st.replenishment,
                "cancel_proxy": st.cancel_proxy,
                "depth_delta_proxy": st.depth_delta_proxy,
                "seen_snapshot": st.seen_snapshot,
                "seen_flow": st.seen_flow,
                "seen_liquidity": st.seen_liquidity,
                "seen_regime": st.seen_regime,
                "perps_seen": sorted(st.perps_seen),
                "perps": dict(st.perps), "venues": dict(st.venues),
                "regime": list(st.regime),
                "prev_regime": (None if st.prev_regime is None
                                else list(st.prev_regime)),
                "last_ts": st.last_ts}
        return {"version": 1, "imb_threshold": self.imb_threshold,
                "accel_threshold": self.accel_threshold,
                "min_depth": self.min_depth,
                "cooldown_ticks": self.cooldown_ticks,
                "states": states,
                "last_fire": [[s, d, t] for (s, d), t in
                              sorted(self._last_fire.items())]}

    @classmethod
    def from_state(cls, d: dict) -> "DetectorEngine":
        obj = cls(imb_threshold=d.get("imb_threshold", 0.6),
                  accel_threshold=d.get("accel_threshold", 0.5),
                  min_depth=d.get("min_depth", 1.0),
                  cooldown_ticks=d.get("cooldown_ticks", 10))
        for sym, sd in (d.get("states") or {}).items():
            st = _SymbolState()
            st.mids = deque(sd.get("mids", []), maxlen=120)
            st.rets = deque(sd.get("rets", []), maxlen=120)
            st.spreads = deque(sd.get("spreads", []), maxlen=40)
            st.flows = deque(sd.get("flows", []), maxlen=10)
            st.liq_hist = deque(sd.get("liq_hist", []), maxlen=20)
            st.hawkes = HawkesFlow.from_state(sd["hawkes"])
            st.flow_z_norm = EWZ.from_state(sd["flow_z_norm"])
            st.flow_z = sd.get("flow_z", 0.0)
            st.accel = sd.get("accel", 0.0)
            st.prev_ratio = sd.get("prev_ratio")
            st.imbalance = sd.get("imbalance", 0.0)
            st.bid_depth = sd.get("bid_depth", 0.0)
            st.ask_depth = sd.get("ask_depth", 0.0)
            st.top_bid_share = sd.get("top_bid_share", 0.0)
            st.top_ask_share = sd.get("top_ask_share", 0.0)
            st.spread_bps = sd.get("spread_bps", 0.0)
            st.replenishment = sd.get("replenishment", 0.0)
            st.cancel_proxy = sd.get("cancel_proxy", 0.0)
            st.depth_delta_proxy = sd.get("depth_delta_proxy", 0.0)
            st.seen_snapshot = sd.get("seen_snapshot", False)
            st.seen_flow = sd.get("seen_flow", False)
            st.seen_liquidity = sd.get("seen_liquidity", False)
            st.seen_regime = sd.get("seen_regime", False)
            st.perps_seen = set(sd.get("perps_seen", []))
            st.perps = dict(sd.get("perps", {}))
            st.venues = dict(sd.get("venues", {}))
            st.regime = tuple(sd.get("regime", ["UNKNOWN", 0.0]))
            pr = sd.get("prev_regime")
            st.prev_regime = None if pr is None else tuple(pr)
            st.last_ts = sd.get("last_ts", 0.0)
            obj._states[sym] = st
        obj._last_fire = {(s, d): float(t)
                          for s, d, t in d.get("last_fire", [])}
        return obj

    # ------------------------------------------------------------ state
    def _state(self, symbol: str) -> _SymbolState:
        return self._states.setdefault(symbol.upper(), _SymbolState())

    def _fire(self, symbol: str, ts: float, dtype: str, raw_score: float,
              direction: str, features: dict) -> dict | None:
        """Cooldown-gated detection dict, or None when cooling down."""
        key = (symbol.upper(), dtype)
        last = self._last_fire.get(key)
        if last is not None and ts - last < self.cooldown_ticks:
            return None
        self._last_fire[key] = ts
        return {"symbol": symbol.upper(), "ts": float(ts),
                "detection_type": dtype,
                "raw_score": round(max(0.0, min(1.0, raw_score)), 4),
                "direction_hint": direction,
                "features": features}

    # ------------------------------------------------------------ inputs
    def on_snapshot(self, p: dict) -> list[dict]:
        """RADAR snapshot payload (mid, bids/asks, buy/sell vol, spread,
        optional ``perps`` summary and ``venues`` map)."""
        symbol = p["symbol"]
        st = self._state(symbol)
        ts = float(p["ts"])
        st.last_ts = ts
        mid = float(p["mid"])
        if st.mids:
            st.rets.append(math.log(mid / st.mids[-1]) if st.mids[-1] > 0 else 0.0)
        st.mids.append(mid)
        bids, asks = p["bids"], p["asks"]
        st.bid_depth = sum(q for _, q in bids)
        st.ask_depth = sum(q for _, q in asks)
        tot = st.bid_depth + st.ask_depth
        st.imbalance = ((st.bid_depth - st.ask_depth) / tot) if tot > 0 else 0.0
        st.top_bid_share = bids[0][1] / st.bid_depth if st.bid_depth > 0 else 0.0
        st.top_ask_share = asks[0][1] / st.ask_depth if st.ask_depth > 0 else 0.0
        st.spread_bps = float(p.get("spread_bps", 0.0))
        st.spreads.append(st.spread_bps)
        st.seen_snapshot = True
        # Flow from the snapshot's own aggressive volumes (same Hawkes as
        # FLOW, so the snapshot path and the flow-metrics path agree).
        buy, sell = float(p["buy_vol"]), float(p["sell_vol"])
        net = buy - sell
        st.flows.append(net)
        st.flow_z = st.flow_z_norm.z(sum(st.flows))
        ratio = st.hawkes.update(buy, sell)
        prev = st.prev_ratio if st.prev_ratio is not None else ratio
        st.accel = ratio - prev
        st.prev_ratio = ratio
        # Perps summary carried by RADAR (OKX-sourced z-scores + raws).
        perps = p.get("perps") or {}
        if perps:
            st.perps = dict(perps)
            for name in perps.get("available", []):
                st.perps_seen.add(name)
            liq_n = perps.get("liq_notional")
            if liq_n is not None:
                st.liq_hist.append(float(liq_n))
        venues = p.get("venues") or {}
        if venues:
            st.venues.update({k: float(v) for k, v in venues.items()})
        out: list[dict] = []
        out += self._check_snapshot_detectors(st, symbol, ts, mid)
        # Flow acceleration is also visible from the snapshot's own Hawkes
        # ratio (the FLOW message path is the primary one; the cooldown
        # keeps the two paths from double-firing).
        d = self._check_flow_acceleration(st, symbol, ts)
        if d is not None:
            out.append(d)
        return out

    def on_flow(self, p: dict) -> list[dict]:
        """FLOW agent metrics payload."""
        symbol = p["symbol"]
        st = self._state(symbol)
        st.last_ts = float(p["ts"])
        st.seen_flow = True
        st.accel = float(p.get("acceleration", st.accel))
        st.flow_z = float(p.get("flow_z", st.flow_z))
        out: list[dict] = []
        d = self._check_flow_acceleration(st, symbol, float(p["ts"]))
        if d is not None:
            out.append(d)
        d = self._check_absorption(st, symbol, float(p["ts"]))
        if d is not None:
            out.append(d)
        d = self._check_momentum_exhaustion(st, symbol, float(p["ts"]))
        if d is not None:
            out.append(d)
        return out

    def on_liquidity(self, p: dict) -> list[dict]:
        """LIQUIDITY agent state payload."""
        symbol = p["symbol"]
        st = self._state(symbol)
        st.last_ts = float(p["ts"])
        st.seen_liquidity = True
        st.imbalance = float(p.get("imbalance", st.imbalance))
        st.bid_depth = float(p.get("bid_depth", st.bid_depth))
        st.ask_depth = float(p.get("ask_depth", st.ask_depth))
        st.top_bid_share = float(p.get("top_bid_share", st.top_bid_share))
        st.top_ask_share = float(p.get("top_ask_share", st.top_ask_share))
        st.spread_bps = float(p.get("spread_bps", st.spread_bps))
        st.replenishment = float(p.get("replenishment", 0.0))
        st.depth_delta_proxy = float(p.get("depth_delta_proxy", 0.0))
        st.cancel_proxy = float(p.get("cancel_proxy", 0.0))
        out: list[dict] = []
        d = self._check_liquidity_imbalance(st, symbol, float(p["ts"]))
        if d is not None:
            out.append(d)
        d = self._check_absorption(st, symbol, float(p["ts"]))
        if d is not None:
            out.append(d)
        d = self._check_order_book_anomaly(st, symbol, float(p["ts"]))
        if d is not None:
            out.append(d)
        d = self._check_momentum_exhaustion(st, symbol, float(p["ts"]))
        if d is not None:
            out.append(d)
        return out

    def on_regime(self, p: dict) -> list[dict]:
        """QUANT regime.state payload: {"regime": [name, confidence]}."""
        symbol = p["symbol"]
        st = self._state(symbol)
        st.last_ts = float(p["ts"])
        st.seen_regime = True
        reg = p.get("regime") or ["UNKNOWN", 0.0]
        new = (str(reg[0]), float(reg[1]))
        prev = st.regime
        st.prev_regime = prev
        st.regime = new
        out: list[dict] = []
        if (prev[0] not in ("UNKNOWN", None) and new[0] != prev[0]
                and new[1] >= 0.5):
            ret5 = self._ret_n(st, 5)
            direction = "UP" if ret5 >= 0 else "DOWN"
            d = self._fire(symbol, float(p["ts"]), REGIME_CHANGE,
                           raw_score=min(1.0, 0.5 + new[1] / 2),
                           direction=direction,
                           features={"from_regime": prev[0], "to_regime": new[0],
                                     "confidence": new[1], "ret_5_bps": round(_bps(ret5), 2)})
            if d is not None:
                out.append(d)
        return out

    def on_monitor(self, p: dict) -> list[dict]:
        """quant.monitor payload — recorded for availability/status only;
        no detector fires on the monitor alone."""
        return []

    # ------------------------------------------------------------ helpers
    def _ret_n(self, st: _SymbolState, n: int) -> float:
        if len(st.mids) <= n:
            return 0.0
        return math.log(st.mids[-1] / st.mids[-1 - n])

    # ------------------------------------------------------------ detectors
    def _check_snapshot_detectors(self, st, symbol, ts, mid) -> list[dict]:
        out: list[dict] = []
        d = self._check_liquidity_imbalance(st, symbol, ts)
        if d is not None:
            out.append(d)
        d = self._check_statistical_deviation(st, symbol, ts, mid)
        if d is not None:
            out.append(d)
        d = self._check_short_term_dislocation(st, symbol, ts)
        if d is not None:
            out.append(d)
        d = self._check_volatility_transition(st, symbol, ts)
        if d is not None:
            out.append(d)
        d = self._check_momentum_exhaustion(st, symbol, ts)
        if d is not None:
            out.append(d)
        d = self._check_absorption(st, symbol, ts)
        if d is not None:
            out.append(d)
        d = self._check_order_book_anomaly(st, symbol, ts)
        if d is not None:
            out.append(d)
        d = self._check_funding(st, symbol, ts)
        if d is not None:
            out.append(d)
        d = self._check_oi(st, symbol, ts)
        if d is not None:
            out.append(d)
        d = self._check_divergence(st, symbol, ts)
        if d is not None:
            out.append(d)
        d = self._check_liquidation_cascade(st, symbol, ts)
        if d is not None:
            out.append(d)
        d = self._check_cross_exchange(st, symbol, ts, mid)
        if d is not None:
            out.append(d)
        return out

    def _check_liquidity_imbalance(self, st, symbol, ts):
        if not st.seen_snapshot and not st.seen_liquidity:
            return None
        heavy = max(st.bid_depth, st.ask_depth)
        if abs(st.imbalance) >= self.imb_threshold and heavy >= self.min_depth:
            return self._fire(symbol, ts, LIQUIDITY_IMBALANCE,
                              raw_score=abs(st.imbalance),
                              direction="UP" if st.imbalance > 0 else "DOWN",
                              features={"imbalance": round(st.imbalance, 4),
                                        "bid_depth": round(st.bid_depth, 4),
                                        "ask_depth": round(st.ask_depth, 4),
                                        "spread_bps": round(st.spread_bps, 3)})
        return None

    def _check_flow_acceleration(self, st, symbol, ts):
        if not (st.seen_flow or st.seen_snapshot):
            return None
        if abs(st.accel) >= self.accel_threshold:
            return self._fire(symbol, ts, FLOW_ACCELERATION,
                              raw_score=min(1.0, abs(st.accel)),
                              direction="UP" if st.accel > 0 else "DOWN",
                              features={"acceleration": round(st.accel, 4),
                                        "flow_z": round(st.flow_z, 4)})
        return None

    def _check_absorption(self, st, symbol, ts):
        if not (st.seen_flow or st.seen_snapshot) or not st.seen_liquidity:
            return None
        if len(st.mids) < 6:
            return None
        ret5 = self._ret_n(st, 5)
        traded = sum(abs(f) for f in st.flows) or 0.0
        if (abs(st.flow_z) >= 2.0 and abs(_bps(ret5)) < 3.0
                and st.replenishment >= 0.5 * max(traded, 0.0) and traded > 0):
            direction = "DOWN" if st.flow_z > 0 else "UP"  # absorbed buys -> DOWN
            return self._fire(symbol, ts, ABSORPTION,
                              raw_score=min(1.0, abs(st.flow_z) / 4.0),
                              direction=direction,
                              features={"flow_z": round(st.flow_z, 4),
                                        "ret_5_bps": round(_bps(ret5), 2),
                                        "replenishment": round(st.replenishment, 4),
                                        "traded": round(traded, 4)})
        return None

    def _check_liquidation_cascade(self, st, symbol, ts):
        if "liq" not in st.perps_seen:
            return None
        liq_z = st.perps.get("liq_flow")
        liq_n = st.perps.get("liq_notional")
        if liq_z is None or liq_n is None or float(liq_n) == 0.0:
            return None
        if abs(float(liq_z)) >= 2.0:
            direction = "DOWN" if float(liq_z) < 0 else "UP"
            return self._fire(symbol, ts, LIQUIDATION_CASCADE,
                              raw_score=min(1.0, abs(float(liq_z)) / 4.0),
                              direction=direction,
                              features={"liq_flow_z": round(float(liq_z), 4),
                                        "liq_notional": round(float(liq_n), 2),
                                        "ret_3_bps": round(_bps(self._ret_n(st, 3)), 2)})
        return None

    def _check_oi(self, st, symbol, ts):
        if "oi" not in st.perps_seen:
            return None
        oi_z = st.perps.get("oi_chg")
        if oi_z is None:
            return None
        if abs(float(oi_z)) >= 2.5:
            ret5 = self._ret_n(st, 5)
            # Continuation: rising OI with the move -> move direction;
            # with no recent move, rising OI leans long.
            if abs(_bps(ret5)) >= 0.5:
                direction = "UP" if ret5 > 0 else "DOWN"
            else:
                direction = "UP" if float(oi_z) > 0 else "DOWN"
            return self._fire(symbol, ts, OI_CHANGE,
                              raw_score=min(1.0, abs(float(oi_z)) / 4.0),
                              direction=direction,
                              features={"oi_chg_z": round(float(oi_z), 4),
                                        "ret_5_bps": round(_bps(ret5), 2)})
        return None

    def _check_funding(self, st, symbol, ts):
        if "funding" not in st.perps_seen:
            return None
        fz = st.perps.get("funding_z")
        if fz is None:
            return None
        if abs(float(fz)) >= 2.5:
            # Crowded longs pay shorts: extreme positive funding reverts DOWN.
            return self._fire(symbol, ts, FUNDING_DISLOCATION,
                              raw_score=min(1.0, abs(float(fz)) / 4.0),
                              direction="DOWN" if float(fz) > 0 else "UP",
                              features={"funding_z": round(float(fz), 4),
                                        "funding": st.perps.get("funding")})
        return None

    def _check_divergence(self, st, symbol, ts):
        if "mark" not in st.perps_seen:
            return None
        div_z = st.perps.get("divergence")
        div_bps = st.perps.get("divergence_bps")
        z = float(div_z) if div_z is not None else 0.0
        bps = float(div_bps) if div_bps is not None else 0.0
        if abs(z) >= 2.5 or abs(bps) >= 20.0:
            # Direction follows the dominant leg: the z-score when it
            # fired, otherwise the raw bps divergence.
            val = z if abs(z) >= 2.5 else bps
            return self._fire(symbol, ts, SPOT_PERP_DIVERGENCE,
                              raw_score=min(1.0, abs(val) / 4.0 + 0.25),
                              direction="UP" if val > 0 else "DOWN",
                              features={"divergence_z": round(z, 4),
                                        "divergence_bps": round(bps, 2)})
        return None

    def _check_cross_exchange(self, st, symbol, ts, mid):
        if len(st.venues) < 2:
            return None
        vals = list(st.venues.values())
        med = statistics.median(vals)
        if med <= 0:
            return None
        spread_bps = (max(vals) - min(vals)) / med * 1e4
        if spread_bps >= 10.0:
            direction = "UP" if mid <= med else "DOWN"
            return self._fire(symbol, ts, CROSS_EXCHANGE,
                              raw_score=min(1.0, spread_bps / 50.0),
                              direction=direction,
                              features={"venue_mids": {k: round(v, 4) for k, v in st.venues.items()},
                                        "venue_spread_bps": round(spread_bps, 2)})
        return None

    def _check_volatility_transition(self, st, symbol, ts):
        if len(st.rets) < 80:
            return None
        recent = list(st.rets)[-20:]
        baseline = list(st.rets)[-80:-20]
        if len(baseline) < 20:
            return None
        sd_recent = statistics.pstdev(recent) if len(recent) > 1 else 0.0
        sd_base = statistics.pstdev(baseline) if len(baseline) > 1 else 0.0
        if sd_base > 0 and sd_recent >= 2.5 * sd_base:
            ret5 = self._ret_n(st, 5)
            return self._fire(symbol, ts, VOLATILITY_TRANSITION,
                              raw_score=min(1.0, (sd_recent / sd_base) / 5.0),
                              direction="UP" if ret5 >= 0 else "DOWN",
                              features={"vol_20": round(sd_recent, 6),
                                        "vol_baseline": round(sd_base, 6),
                                        "vol_ratio": round(sd_recent / sd_base, 2),
                                        "ret_5_bps": round(_bps(ret5), 2)})
        return None

    def _check_order_book_anomaly(self, st, symbol, ts):
        if not st.seen_snapshot and not st.seen_liquidity:
            return None
        tot = st.bid_depth + st.ask_depth
        med_spread = statistics.median(st.spreads) if len(st.spreads) >= 10 else None
        spread_leg = (med_spread is not None and med_spread > 0
                      and st.spread_bps >= max(5.0, 3.0 * med_spread))
        top_leg = max(st.top_bid_share, st.top_ask_share) >= 0.7
        cancel_leg = tot > 0 and st.cancel_proxy >= 0.5 * tot
        if spread_leg or top_leg or cancel_leg:
            if abs(st.imbalance) >= 0.3:
                direction = "UP" if st.imbalance > 0 else "DOWN"
            else:
                direction = "UP" if (st.rets[-1] if st.rets else 0.0) >= 0 else "DOWN"
            legs = [n for n, on in (("spread", spread_leg), ("top_share", top_leg),
                                    ("cancel_proxy", cancel_leg)) if on]
            return self._fire(symbol, ts, ORDER_BOOK_ANOMALY,
                              raw_score=0.9 if len(legs) > 1 else 0.7,
                              direction=direction,
                              features={"legs": legs,
                                        "spread_bps": round(st.spread_bps, 3),
                                        "median_spread_bps": (round(med_spread, 3)
                                                              if med_spread is not None else None),
                                        "top_bid_share": round(st.top_bid_share, 4),
                                        "top_ask_share": round(st.top_ask_share, 4),
                                        "cancel_proxy": round(st.cancel_proxy, 4),
                                        "imbalance": round(st.imbalance, 4)})
        return None

    def _check_statistical_deviation(self, st, symbol, ts, mid):
        if len(st.mids) < 60:
            return None
        window = list(st.mids)[-60:]
        mean = statistics.fmean(window)
        sd = statistics.pstdev(window)
        if sd <= 0:
            return None
        z = (mid - mean) / sd
        if abs(z) >= 3.0:
            return self._fire(symbol, ts, STATISTICAL_DEVIATION,
                              raw_score=min(1.0, abs(z) / 5.0),
                              direction="DOWN" if z > 0 else "UP",
                              features={"z": round(z, 3), "mean": round(mean, 4),
                                        "sd": round(sd, 6)})
        return None

    def _check_momentum_exhaustion(self, st, symbol, ts):
        if len(st.mids) < 21 or not (st.seen_flow or st.seen_snapshot):
            return None
        ret20 = self._ret_n(st, 20)
        if abs(_bps(ret20)) < 25.0:
            return None
        # Flow decelerating against the move + book flipped against it.
        if not (abs(st.accel) >= 0.3 and (st.accel > 0) != (ret20 > 0)):
            return None
        if st.seen_liquidity and (st.imbalance > 0) == (ret20 > 0):
            return None  # book still agrees with the move: not exhausted
        return self._fire(symbol, ts, MOMENTUM_EXHAUSTION,
                          raw_score=min(1.0, abs(_bps(ret20)) / 100.0),
                          direction="DOWN" if ret20 > 0 else "UP",
                          features={"ret_20_bps": round(_bps(ret20), 2),
                                    "acceleration": round(st.accel, 4),
                                    "imbalance": round(st.imbalance, 4)})

    def _check_short_term_dislocation(self, st, symbol, ts):
        if len(st.rets) < 30 or not st.rets:
            return None
        window = list(st.rets)[-30:]
        sd = statistics.pstdev(window)
        jump = st.rets[-1]
        if sd > 0 and abs(jump) >= 4.0 * sd and abs(st.flow_z) < 1.0:
            return self._fire(symbol, ts, SHORT_TERM_DISLOCATION,
                              raw_score=min(1.0, abs(jump) / (sd * 8.0)),
                              direction="DOWN" if jump > 0 else "UP",
                              features={"jump_bps": round(_bps(jump), 2),
                                        "ret_sd_bps": round(_bps(sd), 2),
                                        "flow_z": round(st.flow_z, 4)})
        return None

    # ------------------------------------------------------------ availability
    def status(self, symbol: str = "BTCUSDT") -> dict:
        """Per-detector availability for ``symbol``: {type: {available,
        reason}}. A detector is unavailable when its inputs have never
        been seen — it is listed here, never silently skipped."""
        st = self._states.get(symbol.upper())
        if st is None:
            return {t: {"available": False,
                        "reason": "no data for this symbol yet"}
                    for t in DETECTION_TYPES}
        hist = len(st.mids)
        return {
            LIQUIDITY_IMBALANCE: {
                "available": st.seen_snapshot or st.seen_liquidity,
                "reason": "needs a book (snapshot or liquidity state)"},
            ABSORPTION: {
                "available": (st.seen_flow or st.seen_snapshot) and st.seen_liquidity,
                "reason": "needs flow + liquidity state"},
            FLOW_ACCELERATION: {
                "available": st.seen_flow or st.seen_snapshot,
                "reason": "needs flow metrics or snapshot volumes"},
            LIQUIDATION_CASCADE: {
                "available": "liq" in st.perps_seen,
                "reason": ("OKX liquidation events received" if "liq" in st.perps_seen
                           else "no liquidation event ever seen — OKX is the only "
                                "liquidation source (Bybit has no liquidation WS "
                                "topic for linear contracts)")},
            OI_CHANGE: {
                "available": "oi" in st.perps_seen,
                "reason": ("OKX OI received" if "oi" in st.perps_seen
                           else "no OI observation ever seen — OKX only (Bybit "
                                "OI has no public WS topic; its REST is 403'd)")},
            FUNDING_DISLOCATION: {
                "available": "funding" in st.perps_seen,
                "reason": ("OKX funding received" if "funding" in st.perps_seen
                           else "no funding observation ever seen — OKX only")},
            SPOT_PERP_DIVERGENCE: {
                "available": "mark" in st.perps_seen,
                "reason": ("OKX mark price received" if "mark" in st.perps_seen
                           else "no mark price ever seen — OKX only")},
            CROSS_EXCHANGE: {
                "available": len(st.venues) >= 2,
                "reason": (f"{len(st.venues)} venue(s) live"
                           if len(st.venues) < 2 else
                           f"{len(st.venues)} venues live")},
            VOLATILITY_TRANSITION: {
                "available": st.seen_snapshot,
                "reason": (f"needs 80 ticks of history ({hist} seen)"
                           if hist < 80 else "80+ ticks of history available")},
            ORDER_BOOK_ANOMALY: {
                "available": st.seen_snapshot or st.seen_liquidity,
                "reason": "needs a book (snapshot or liquidity state)"},
            STATISTICAL_DEVIATION: {
                "available": st.seen_snapshot,
                "reason": (f"needs 60 ticks of history ({hist} seen)"
                           if hist < 60 else "60+ ticks of history available")},
            MOMENTUM_EXHAUSTION: {
                "available": (st.seen_flow or st.seen_snapshot) and st.seen_liquidity,
                "reason": "needs flow + liquidity state + 20-tick history"},
            SHORT_TERM_DISLOCATION: {
                "available": st.seen_snapshot,
                "reason": (f"needs 30 ticks of history ({hist} seen)"
                           if hist < 30 else "30+ ticks of history available")},
            REGIME_CHANGE: {
                "available": st.seen_regime,
                "reason": ("regime state received" if st.seen_regime
                           else "no regime state ever seen")},
        }
