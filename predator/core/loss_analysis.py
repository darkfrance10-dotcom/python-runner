"""Stage 9 — Learning from losses (Part 11). Pure module, no I/O.

After EVERY losing trade (realized loss, incl. stop-loss exits and
funding-dragged losers) this module produces a structured
``LossAnalysis``: which prediction failed, which assumptions were
wrong, which signals misled, whether the regime changed, execution
quality, overconfidence, and opportunity misclassification.

CLASSIFICATION (deterministic decision tree — one primary class per
loss, evaluated in this priority order; the first rule that fires
wins, and the fired rules are recorded in ``class_reasons``):

1. ``bad_execution`` — the trade lost money to the plumbing, not the
   model. Fires when ANY of:
   - E1 slippage: max(|entry slippage|, |exit slippage|) >= 5x the
     expected slippage (the evaluation's cost model at entry, or the
     2.0 bps default when no evaluation exists).
   - E2 funding drag: funding paid while the trade was open >= 50%
     of the realized loss magnitude.
   - E3 partial fill: filled qty < 50% of the requested qty
     (``min_fill_fraction`` — the same threshold ARBITER uses for
     fillability, Stage 6).
   - E4 queue wait: a resting order waited > 20 ticks from decision
     to fill (market orders fill in ~1 tick, so this only fires for
     limits that sat in the book while the edge decayed).
2. ``regime_change`` — R1: the regime at exit differs from the regime
   at entry, with BOTH known (not UNKNOWN). A flip into UNKNOWN does
   not count — that is missing data, not a change.
3. ``bad_prediction`` — the model itself failed, with POSITIVE
   evidence (a loss alone is never enough). Fires when ANY of:
   - P1 overconfidence: in this (head, regime, p-bucket) the head's
     realized frequency over >= 10 matured outcomes is below the
     stated p by more than 0.15.
   - P2 out-of-distribution: the entry features sit outside the
     distribution of past entries (>= 2 features at |z| >= 3, or any
     single feature at |z| >= 4, vs the analyzer's running entry
     distribution — see the OOD note below).
   - P3 misleading signals: an entry feature's |contribution| is >=
     2x the mean |contribution| of that feature across past WINNING
     trades (>= 5 winners carrying that feature) — the signal was
     loud at entry and wrong.
4. ``normal_loss`` — everything else. A loss at stated probability p
   is expected with probability (1 - p): a 0.65-p trade loses ~35% of
   the time, a 0.9-p trade ~10%. A single such loss, with clean
   execution, no regime flip and no P1/P2/P3 evidence, is
   statistically expected — the framework must NOT treat it as a
   model failure. This is the default, not the exception.

OOD NOTE (honest limitation): the head's internal training
distribution (its EWZ normalizers) is not exposed per tick, so the
OOD flag is computed against the analyzer's OWN running distribution
of observed entry features (Welford mean/variance, updated AFTER the
z-score is computed so a trade never judges itself). It answers
"was this entry unusual vs the entries this system has traded", not
"vs the head's training set". Wiring the head's EWZ stats in is
Stage 10 real-data work. Below 10 prior entries the flag is
``unknown`` (insufficient data) and never fires.

SAFE ONLINE LEARNING (``SafeUpdater``):
- Every calibration update driven by loss analysis is BOUNDED: a
  proposed step larger than ``MAX_UPDATE_STEP`` (0.01, in log-odds
  offset units) is clamped to it and logged as damped.
- DRIFT GUARD: a proposed step larger than ``DRIFT_LIMIT`` (0.05) is
  damped to ``MAX_UPDATE_STEP`` AND flagged ``drift_tripped`` — it is
  never applied silently at full strength.
- CUMULATIVE CAP (Stage 11, Part 13 follow-up to the Stage 10 shadow
  finding): the cumulative offset per head is clamped to
  ``±MAX_CUMULATIVE_OFFSET`` (0.5 log-odds — at p=0.5 that moves the
  probability to 0.62 / 0.38, a meaningful but bounded correction).
  The per-step cap alone did NOT bound the total: the Stage 10 shadow
  run walked the offset to −4.7491 over 4970 same-direction outcomes
  and the shadow probability to ~0.009. With the cap, no sequence of
  outcomes — however long, however one-sided — can push any head's
  offset beyond ±0.5. A step that would cross the cap is applied
  partially (up to the cap) and logged as ``capped``. Optional
  per-outcome ``decay`` (default 0.0, off) shrinks the existing offset
  by ``(1 - decay)`` before each new step, so old evidence fades; it
  is an additional bound, not a replacement for the cap.
- MATURED OUTCOMES ONLY: ``apply_outcome`` refuses in-flight / open
  labels (``resolved=False`` raises). The analyzer only ever feeds it
  closed trades.
- NO SIZE-UP AFTER LOSSES, EVER: ``loss_multiplier`` is identically
  1.0 — the risk-per-trade used by SURVIVOR never rises after a loss
  (``Survivor.check_order`` enforces ``0 < multiplier <= 1`` and
  raises otherwise). Any future reduction is an operator decision,
  not an automatic martingale in reverse.
- The bounded offsets are computed, logged, persisted and reported —
  they are NOT injected into the live heads in this stage (the live
  heads keep learning only from their own matured labels; auto-applying
  loss-driven offsets to live predictions needs out-of-sample
  validation on real data — Stage 10). The one LIVE effect of loss
  learning in this stage is demotion through the existing
  ``CalibrationMonitor`` path (see ``LossMonitor.demotion_candidates``
  and the ``quant.loss_feedback`` bus topic).

MONITORING (``LossMonitor``): aggregates LossAnalysis records into
per-head / per-regime / per-detector-type loss rates vs the expected
rate (1 - mean stated p), an overconfidence trend (mean stated p
minus realized frequency, per head, over time) and an execution-cost
trend (mean slippage ratio, mean funding share). A head whose realized
loss rate persistently exceeds its stated probability (loss rate -
expected >= 0.15 over >= 20 resolved trades) is a demotion candidate
— the LOSS agent reports it and QUANT demotes through the existing
monitor ``demote()`` path (same status field, same events list as the
skill demotion; re-promotion stays the existing skill-based
hysteresis path).

REPORTING (``build_daily_report``): one typed dict per event-time day
(``day = int(ts // 86400)``, the same day definition SURVIVOR uses),
with counts by class, worst losses, heads/detectors exceeding
expectation, and actions taken (demotions, damped updates). The
Telegram stage (Stage 12) renders it via ``render_text`` — no
Telegram code lives here.

All market-data results are SYNTHETIC unless a ``data_provenance``
of "recorded" / "live" is passed in — no real recorded data exists
yet (Stage 8).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# ------------------------------------------------------------ documented bounds
SLIPPAGE_RATIO_BAD = 5.0      # E1: realized slippage >= 5x expected
FUNDING_SHARE_BAD = 0.5       # E2: funding paid >= 50% of the loss
FILL_SHORTFALL_BAD = 0.5      # E3: filled < 50% of requested
QUEUE_WAIT_BAD_TICKS = 20     # E4: resting order waited > 20 ticks
OVERCONFIDENCE_TOL = 0.15     # P1: realized freq < stated p - 0.15
OVERCONFIDENCE_MIN_N = 10     # P1: needs >= 10 matured outcomes in bucket
OOD_MIN_ENTRIES = 10          # P2: needs >= 10 prior entries
OOD_Z_SINGLE = 4.0            # P2: any single feature |z| >= 4
OOD_Z_MULTI = 3.0             # P2: >= 2 features at |z| >= 3
OOD_MIN_FLAGS = 2
MISLEAD_RATIO = 2.0           # P3: |entry contribution| >= 2x winner mean
MISLEAD_MIN_WINNERS = 5       # P3: needs >= 5 winners carrying the feature
DEMOTE_MIN_N = 20             # demotion: >= 20 resolved trades for a head
DEMOTE_EXCESS = 0.15          # demotion: loss rate - expected >= 0.15
MAX_UPDATE_STEP = 0.01        # safe-update bound (log-odds offset units)
DRIFT_LIMIT = 0.05            # drift guard: proposed step above this trips
MAX_CUMULATIVE_OFFSET = 0.5   # Stage 11: cumulative offset cap per head
# (log-odds units). The Stage 10 shadow run reached -4.7491 with a
# per-step cap only; 0.5 bounds the total walk while still allowing a
# real correction (p=0.5 -> 0.62 at +0.5). Any value is a judgement
# call, not a fitted constant — re-check once real outcomes exist.
EXPECTED_SLIPPAGE_DEFAULT_BPS = 2.0  # when no evaluation cost exists
P_BUCKET_WIDTH = 0.1          # overconfidence buckets: 0.5-0.6, ..., 0.9-1.0

CLASSES = ("bad_prediction", "bad_execution", "regime_change", "normal_loss")


def event_day(ts: float) -> int:
    """Event-time day (same definition SURVIVOR uses for day rollover)."""
    return int(float(ts) // 86400)


def p_bucket(p: float) -> str:
    """0.1-wide bucket label for a stated probability (clamped)."""
    lo = min(0.9, max(0.0, math.floor(float(p) / P_BUCKET_WIDTH)
                      * P_BUCKET_WIDTH))
    return f"{lo:.1f}-{(lo + P_BUCKET_WIDTH):.1f}"


def features_from_snapshot(payload: dict) -> dict:
    """Stationary entry features from a RADAR snapshot payload. Only
    ratios/spreads — the mid level itself is not a feature (it is not
    stationary and would fake OOD flags on every trend)."""
    bids = payload.get("bids") or []
    asks = payload.get("asks") or []
    bid_q = sum(float(q) for _, q in bids[:1])
    ask_q = sum(float(q) for _, q in asks[:1])
    mid = float(payload.get("mid") or 0.0)
    spread_bps = 0.0
    if bids and asks and mid > 0:
        spread_bps = (float(asks[0][0]) - float(bids[0][0])) / mid * 1e4
    buy_vol = float(payload.get("buy_vol") or 0.0)
    sell_vol = float(payload.get("sell_vol") or 0.0)
    tot = buy_vol + sell_vol
    return {
        "imbalance": ((bid_q - ask_q) / (bid_q + ask_q)
                      if (bid_q + ask_q) > 0 else 0.0),
        "spread_bps": round(spread_bps, 4),
        "flow_ratio": (buy_vol / tot if tot > 0 else 0.5),
    }


# ------------------------------------------------------------ the record
@dataclass
class LossAnalysis:
    trade_id: str
    symbol: str
    side: int
    open_ts: float
    close_ts: float
    day: int
    pnl: float
    entry_price: float
    exit_price: float
    qty: float
    requested_qty: float
    reason: str  # stop | target | time
    head: str
    p_stated: float | None
    calibration_state: dict = field(default_factory=dict)
    regime_entry: str = "UNKNOWN"
    regime_exit: str = "UNKNOWN"
    regime_changed: bool = False
    ood: bool = False
    ood_unknown: bool = False
    ood_features: list = field(default_factory=list)
    misleading_signals: list = field(default_factory=list)
    overconfident: bool = False
    bucket: dict = field(default_factory=dict)
    execution: dict = field(default_factory=dict)
    detector_type: str = "unknown"
    detector_base_rate: dict = field(default_factory=dict)
    primary_class: str = "normal_loss"
    class_reasons: list = field(default_factory=list)
    data_provenance: str = "synthetic"

    def to_dict(self) -> dict:
        return {
            "trade_id": self.trade_id, "symbol": self.symbol,
            "side": self.side, "open_ts": self.open_ts,
            "close_ts": self.close_ts, "day": self.day,
            "pnl": round(self.pnl, 4), "entry_price": self.entry_price,
            "exit_price": self.exit_price, "qty": self.qty,
            "requested_qty": self.requested_qty, "reason": self.reason,
            "head": self.head, "p_stated": self.p_stated,
            "calibration_state": dict(self.calibration_state),
            "regime_entry": self.regime_entry,
            "regime_exit": self.regime_exit,
            "regime_changed": self.regime_changed,
            "ood": self.ood, "ood_unknown": self.ood_unknown,
            "ood_features": list(self.ood_features),
            "misleading_signals": list(self.misleading_signals),
            "overconfident": self.overconfident,
            "bucket": dict(self.bucket),
            "execution": dict(self.execution),
            "detector_type": self.detector_type,
            "detector_base_rate": dict(self.detector_base_rate),
            "primary_class": self.primary_class,
            "class_reasons": list(self.class_reasons),
            "data_provenance": self.data_provenance,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LossAnalysis":
        return cls(
            trade_id=str(d["trade_id"]), symbol=str(d["symbol"]),
            side=int(d["side"]), open_ts=float(d["open_ts"]),
            close_ts=float(d["close_ts"]), day=int(d["day"]),
            pnl=float(d["pnl"]), entry_price=float(d["entry_price"]),
            exit_price=float(d["exit_price"]), qty=float(d["qty"]),
            requested_qty=float(d.get("requested_qty", d["qty"])),
            reason=str(d.get("reason", "")), head=str(d.get("head", "unknown")),
            p_stated=(None if d.get("p_stated") is None
                      else float(d["p_stated"])),
            calibration_state=dict(d.get("calibration_state") or {}),
            regime_entry=str(d.get("regime_entry", "UNKNOWN")),
            regime_exit=str(d.get("regime_exit", "UNKNOWN")),
            regime_changed=bool(d.get("regime_changed", False)),
            ood=bool(d.get("ood", False)),
            ood_unknown=bool(d.get("ood_unknown", False)),
            ood_features=list(d.get("ood_features") or []),
            misleading_signals=list(d.get("misleading_signals") or []),
            overconfident=bool(d.get("overconfident", False)),
            bucket=dict(d.get("bucket") or {}),
            execution=dict(d.get("execution") or {}),
            detector_type=str(d.get("detector_type", "unknown")),
            detector_base_rate=dict(d.get("detector_base_rate") or {}),
            primary_class=str(d.get("primary_class", "normal_loss")),
            class_reasons=list(d.get("class_reasons") or []),
            data_provenance=str(d.get("data_provenance", "synthetic")))


# ------------------------------------------------------------ classification
def classify_loss(evidence: dict) -> tuple[str, list[str]]:
    """Deterministic decision tree over a flat evidence dict.

    Expected keys: entry_slippage_bps, exit_slippage_bps,
    expected_slippage_bps, funding_paid, pnl (negative), filled_qty,
    requested_qty, queue_wait_ticks, regime_entry, regime_exit,
    overconfident (bool), ood (bool), misleading_signals (list).
    Returns (primary_class, [fired rule ids in priority order]).
    """
    reasons: list[str] = []
    pnl = float(evidence.get("pnl") or 0.0)
    loss_mag = abs(pnl)
    expected_slip = max(0.5, float(evidence.get("expected_slippage_bps")
                                   or EXPECTED_SLIPPAGE_DEFAULT_BPS))
    worst_slip = max(abs(float(evidence.get("entry_slippage_bps") or 0.0)),
                     abs(float(evidence.get("exit_slippage_bps") or 0.0)))
    slip_ratio = worst_slip / expected_slip
    funding = float(evidence.get("funding_paid") or 0.0)
    filled = float(evidence.get("filled_qty") or 0.0)
    requested = float(evidence.get("requested_qty") or filled)
    wait = float(evidence.get("queue_wait_ticks") or 0.0)

    # 1. bad_execution — any single plumbing defect fires it.
    if slip_ratio >= SLIPPAGE_RATIO_BAD:
        reasons.append(f"E1 slippage {worst_slip:.2f} bps is "
                       f"{slip_ratio:.1f}x expected {expected_slip:.2f} bps")
    if loss_mag > 0 and funding >= FUNDING_SHARE_BAD * loss_mag:
        reasons.append(f"E2 funding paid {funding:.4f} is "
                       f"{funding / loss_mag:.0%} of the loss")
    if requested > 0 and filled < FILL_SHORTFALL_BAD * requested:
        reasons.append(f"E3 partial fill {filled:.4f}/{requested:.4f} "
                       f"(< {FILL_SHORTFALL_BAD:.0%} of requested)")
    if wait > QUEUE_WAIT_BAD_TICKS:
        reasons.append(f"E4 queue wait {wait:.0f} ticks "
                       f"(> {QUEUE_WAIT_BAD_TICKS})")
    if reasons:
        return "bad_execution", reasons

    # 2. regime_change — both regimes known and different.
    reg_in = str(evidence.get("regime_entry") or "UNKNOWN")
    reg_out = str(evidence.get("regime_exit") or "UNKNOWN")
    if reg_in != "UNKNOWN" and reg_out != "UNKNOWN" and reg_in != reg_out:
        return "regime_change", [
            f"R1 regime {reg_in} -> {reg_out} between entry and exit"]

    # 3. bad_prediction — positive evidence of model failure only.
    if evidence.get("overconfident"):
        reasons.append("P1 overconfident in (head, regime, p-bucket)")
    if evidence.get("ood"):
        reasons.append("P2 entry features out-of-distribution")
    if evidence.get("misleading_signals"):
        reasons.append("P3 misleading signals at entry: "
                       + ", ".join(str(m.get("feature"))
                                   for m in evidence["misleading_signals"]))
    if reasons:
        return "bad_prediction", reasons

    # 4. normal_loss — a loss at stated p is expected (1 - p) of the time.
    p = evidence.get("p_stated")
    note = ("no execution defect, no regime flip, no overconfidence / "
            "OOD / misleading-signal evidence")
    if p is not None:
        note += (f"; losing at stated p={float(p):.2f} is expected "
                 f"{(1 - float(p)):.0%} of the time")
    return "normal_loss", [note]


# ------------------------------------------------------------ safe online learning
class SafeUpdater:
    """Bounded, drift-guarded calibration updates from MATURED outcomes.

    The update is a log-odds offset per head: ``delta = lr * (y - p)``
    (a loss at high stated p pushes the offset down). The offset ledger
    is computed, logged, persisted and reported — it is NOT injected
    into the live heads in this stage (see the module docstring).
    """

    def __init__(self, lr: float = 0.05, max_step: float = MAX_UPDATE_STEP,
                 drift_limit: float = DRIFT_LIMIT,
                 max_cumulative_offset: float = MAX_CUMULATIVE_OFFSET,
                 decay: float = 0.0):
        self.lr = float(lr)
        self.max_step = float(max_step)
        self.drift_limit = float(drift_limit)
        if max_cumulative_offset <= 0:
            raise ValueError("max_cumulative_offset must be > 0")
        self.max_cumulative_offset = float(max_cumulative_offset)
        if not 0.0 <= float(decay) < 1.0:
            raise ValueError("decay must be in [0, 1)")
        self.decay = float(decay)
        self.offsets: dict[str, float] = {}   # head -> cumulative offset
        self.events: list[dict] = []          # damped / drift / capped events

    def bounded_step(self, proposed: float) -> tuple[float, bool, bool]:
        """Clamp one proposed step. Returns (applied, damped, drift_tripped).
        A single extreme outcome can never move a weight beyond
        ``max_step``; anything above ``drift_limit`` is flagged."""
        proposed = float(proposed)
        if abs(proposed) <= self.max_step:
            return proposed, False, False
        drift = abs(proposed) > self.drift_limit
        applied = math.copysign(self.max_step, proposed)
        return applied, True, drift

    def apply_outcome(self, head: str, p_stated: float, y: int, *,
                      resolved: bool, ts: float = 0.0) -> dict:
        """Apply one MATURED outcome (y in {0, 1}) to the head's offset.
        Raises ValueError on an in-flight / open label — updates use
        only matured, resolved outcomes, never open positions."""
        if not resolved:
            raise ValueError(
                "SafeUpdater refuses in-flight labels: only matured, "
                "resolved outcomes may drive an update")
        if y not in (0, 1):
            raise ValueError(f"y must be 0 or 1, got {y!r}")
        proposed = self.lr * (int(y) - float(p_stated))
        applied, damped, drift = self.bounded_step(proposed)
        # Stage 11 cumulative bound: decay first (old evidence fades),
        # then clamp the TOTAL offset to +/-max_cumulative_offset. A
        # step that would cross the cap is applied partially, up to
        # the cap, and logged as capped — the offset can never walk
        # past the bound, however long the same-direction sequence.
        prior = self.offsets.get(head, 0.0) * (1.0 - self.decay)
        new_offset = prior + applied
        cap = self.max_cumulative_offset
        capped = False
        if new_offset > cap:
            applied = cap - prior
            new_offset = cap
            capped = True
        elif new_offset < -cap:
            applied = -cap - prior
            new_offset = -cap
            capped = True
        self.offsets[head] = new_offset
        rec = {"head": head, "ts": float(ts), "p_stated": round(float(p_stated), 4),
               "y": int(y), "proposed": round(proposed, 4),
               "applied": round(applied, 4), "damped": damped,
               "drift_tripped": drift,
               "capped": capped,
               "offset": round(self.offsets[head], 4)}
        if damped or drift or capped:
            self.events.append(rec)
        return rec

    @staticmethod
    def loss_multiplier(consecutive_losses: int) -> float:
        """Size multiplier after a loss streak: identically 1.0. Losses
        NEVER raise position size (no martingale, no recovery sizing).
        The return value is a constant by design, not a function of the
        streak — the streak is accepted only so callers cannot silently
        pass a different rule later."""
        _ = consecutive_losses
        return 1.0

    @staticmethod
    def loss_adjusted_risk_per_trade(base_risk: float,
                                     consecutive_losses: int) -> float:
        """Risk-per-trade after losses: the base value, unchanged. Any
        reduction is an operator decision, never an automatic step."""
        if base_risk <= 0:
            raise ValueError("base_risk must be > 0")
        return float(base_risk) * SafeUpdater.loss_multiplier(consecutive_losses)

    def state_dict(self) -> dict:
        return {"lr": self.lr, "max_step": self.max_step,
                "drift_limit": self.drift_limit,
                "max_cumulative_offset": self.max_cumulative_offset,
                "decay": self.decay,
                "offsets": dict(self.offsets), "events": list(self.events)}

    @classmethod
    def from_state(cls, d: dict) -> "SafeUpdater":
        obj = cls(lr=d.get("lr", 0.05), max_step=d.get("max_step", MAX_UPDATE_STEP),
                  drift_limit=d.get("drift_limit", DRIFT_LIMIT),
                  max_cumulative_offset=d.get(
                      "max_cumulative_offset", MAX_CUMULATIVE_OFFSET),
                  decay=d.get("decay", 0.0))
        # A pre-Stage-11 persisted offset may exceed the cap (the
        # Stage 10 shadow run reached -4.7491): clamp on load so no
        # restored state can carry an unbounded offset.
        cap = obj.max_cumulative_offset
        obj.offsets = {str(k): max(-cap, min(cap, float(v)))
                       for k, v in (d.get("offsets") or {}).items()}
        obj.events = list(d.get("events") or [])
        return obj


# ------------------------------------------------------------ the analyzer
class LossAnalyzer:
    """Owns open-trade entry contexts and turns every closed losing
    trade into a LossAnalysis. Winning closes update the winner
    statistics (misleading-signal baseline, bucket frequencies) and
    reset the loss streak — they produce no analysis record."""

    def __init__(self, data_provenance: str = "synthetic"):
        self.data_provenance = data_provenance
        self.open_trades: dict[str, dict] = {}   # trade_id -> entry ctx
        self.analyses: list[LossAnalysis] = []
        self.consecutive_losses = 0
        self.n_trades = 0
        self.n_losses = 0
        # Running entry-feature distribution (Welford), for the OOD flag.
        self._feat_n: dict[str, int] = {}
        self._feat_mean: dict[str, float] = {}
        self._feat_m2: dict[str, float] = {}
        # Winner contribution means, for the misleading-signal flag.
        self._win_contrib: dict[str, list[float]] = {}
        # Matured-outcome buckets: (head, regime, p-bucket) -> [n, wins].
        self.buckets: dict[tuple, list] = {}
        # Per-head / per-regime / per-detector matured counts: key -> [n, wins, sum_p].
        self.head_stats: dict[str, list] = {}
        self.regime_stats: dict[str, list] = {}
        self.detector_stats: dict[str, list] = {}
        self.updater = SafeUpdater()

    # ------------------------------------------------------------ OOD + misleading
    def _ood_flag(self, features: dict) -> tuple[bool, bool, list[dict]]:
        """(ood, unknown, flagged features). Computed BEFORE the entry
        joins the running distribution. Unknown until >= 10 priors."""
        flagged = []
        for name, value in features.items():
            n = self._feat_n.get(name, 0)
            if n < OOD_MIN_ENTRIES:
                return False, True, []
            mean = self._feat_mean[name]
            var = self._feat_m2[name] / max(1, n - 1)
            sd = math.sqrt(var) if var > 0 else 0.0
            if sd <= 0:
                continue
            z = (float(value) - mean) / sd
            if abs(z) >= OOD_Z_SINGLE:
                flagged.append({"feature": name, "z": round(z, 2),
                                "value": round(float(value), 4)})
        # Multi-flag rule: >= 2 features at |z| >= 3.
        multi = []
        for name, value in features.items():
            n = self._feat_n.get(name, 0)
            if n < OOD_MIN_ENTRIES:
                continue
            var = self._feat_m2[name] / max(1, n - 1)
            sd = math.sqrt(var) if var > 0 else 0.0
            if sd > 0 and abs((float(value) - self._feat_mean[name]) / sd) >= OOD_Z_MULTI:
                multi.append({"feature": name,
                              "z": round((float(value) - self._feat_mean[name]) / sd, 2),
                              "value": round(float(value), 4)})
        if len(multi) >= OOD_MIN_FLAGS:
            seen = {f["feature"] for f in flagged}
            return True, False, flagged + [f for f in multi if f["feature"] not in seen]
        if flagged:
            return True, False, flagged
        return False, False, []

    def _update_feature_dist(self, features: dict) -> None:
        for name, value in features.items():
            v = float(value)
            n = self._feat_n.get(name, 0) + 1
            mean = self._feat_mean.get(name, v)
            delta = v - mean
            mean += delta / n
            m2 = self._feat_m2.get(name, 0.0) + delta * (v - mean)
            self._feat_n[name] = n
            self._feat_mean[name] = mean
            self._feat_m2[name] = m2

    def _misleading(self, evidence: list) -> list[dict]:
        """Entry contributions >= 2x the winners' mean |contribution|."""
        out = []
        for row in evidence or []:
            feat = str(row.get("feature"))
            try:
                contrib = float(row.get("contribution"))
            except (TypeError, ValueError):
                continue
            wins = self._win_contrib.get(feat, [])
            if len(wins) < MISLEAD_MIN_WINNERS:
                continue
            mean_win = sum(abs(c) for c in wins) / len(wins)
            if mean_win > 0 and abs(contrib) >= MISLEAD_RATIO * mean_win:
                out.append({"feature": feat,
                            "entry_contribution": round(contrib, 4),
                            "winner_mean_abs": round(mean_win, 4)})
        return out

    # ------------------------------------------------------------ entry / exit
    def note_open(self, ctx: dict) -> str:
        """Record an opened trade's entry context. Returns the trade id.
        The OOD / misleading flags are computed here, at entry time —
        never recomputed from the future."""
        trade_id = str(ctx["trade_id"])
        features = dict(ctx.get("features") or {})
        ood, ood_unknown, ood_feats = self._ood_flag(features)
        misleading = self._misleading(ctx.get("evidence") or [])
        stored = dict(ctx)
        stored["features"] = features
        stored["ood"] = ood
        stored["ood_unknown"] = ood_unknown
        stored["ood_features"] = ood_feats
        stored["misleading_signals"] = misleading
        self.open_trades[trade_id] = stored
        self._update_feature_dist(features)
        return trade_id

    def note_close(self, trade_id: str, close: dict) -> LossAnalysis | None:
        """Close a trade. Winners update winner stats + streak reset and
        return None. Losers return their LossAnalysis. Unknown trade ids
        (no entry context — e.g. a position opened before a relay that
        lost its context) return None and are counted, never invented:
        the analysis needs the entry context to exist."""
        ctx = self.open_trades.pop(str(trade_id), None)
        if ctx is None:
            return None
        pnl = float(close.get("pnl") or 0.0)
        self.n_trades += 1
        head = str(ctx.get("head") or "unknown")
        regime = str(ctx.get("regime_entry") or "UNKNOWN")
        p = ctx.get("p_stated")
        y = 1 if pnl > 0 else 0
        # Matured-outcome bookkeeping (both winners and losers): the
        # trade is closed, so its outcome is resolved — this is the
        # ONLY place outcomes enter the buckets / updater.
        if p is not None:
            key = (head, regime, p_bucket(float(p)))
            row = self.buckets.setdefault(key, [0, 0])
            row[0] += 1
            row[1] += y
            self.updater.apply_outcome(head, float(p), y, resolved=True,
                                       ts=float(close.get("close_ts") or 0.0))
        for stats, k in ((self.head_stats, head),
                         (self.regime_stats, regime),
                         (self.detector_stats, str(ctx.get("detector_type") or "unknown"))):
            row = stats.setdefault(k, [0, 0, 0.0])
            row[0] += 1
            row[1] += y
            if p is not None:
                row[2] += float(p)
        if pnl >= 0:
            # Winner: feed the misleading-signal baseline, reset streak.
            for row in ctx.get("evidence") or []:
                try:
                    c = float(row.get("contribution"))
                except (TypeError, ValueError):
                    continue
                self._win_contrib.setdefault(str(row.get("feature")), []).append(c)
            self.consecutive_losses = 0
            return None
        # Loser: build the analysis.
        self.n_losses += 1
        self.consecutive_losses += 1
        funding_paid = float(close.get("funding_paid") or 0.0) \
            - float(ctx.get("funding_paid_at_open") or 0.0)
        regime_exit = str(close.get("regime_exit") or "UNKNOWN")
        bucket_key = (head, regime, p_bucket(float(p))) if p is not None else None
        brow = self.buckets.get(bucket_key) if bucket_key else None
        overconfident = False
        bucket_info: dict = {}
        if p is not None and brow is not None:
            n_b, wins_b = brow
            freq = wins_b / n_b if n_b else 0.0
            bucket_info = {"key": [head, regime, p_bucket(float(p))],
                           "n": n_b, "realized_freq": round(freq, 4),
                           "stated_p": round(float(p), 4)}
            overconfident = (n_b >= OVERCONFIDENCE_MIN_N
                             and freq < float(p) - OVERCONFIDENCE_TOL)
        det = str(ctx.get("detector_type") or "unknown")
        drow = self.detector_stats.get(det, [0, 0, 0.0])
        det_info = {"n": drow[0],
                    "win_rate": round(drow[1] / drow[0], 4) if drow[0] else None,
                    "mean_stated_p": round(drow[2] / drow[0], 4) if drow[0] else None}
        expected_slip = float(ctx.get("expected_slippage_bps")
                              or EXPECTED_SLIPPAGE_DEFAULT_BPS)
        entry_slip = float(ctx.get("entry_slippage_bps") or 0.0)
        exit_slip = float(close.get("exit_slippage_bps") or 0.0)
        worst_slip = max(abs(entry_slip), abs(exit_slip))
        filled = float(ctx.get("qty") or 0.0)
        requested = float(ctx.get("requested_qty") or filled)
        # E4 queue wait: decision -> OPEN fill (how long the order sat
        # in the book before it filled). The close time is the hold
        # time, not the queue wait — measuring to the close would flag
        # every multi-day trade (a day-5 close is 432000 ticks after a
        # day-0 decision) and is not what E4 means.
        wait = float(ctx.get("open_ts") or 0.0) - float(
            ctx.get("decision_ts") or ctx.get("open_ts") or 0.0)
        execution = {
            "entry_slippage_bps": round(entry_slip, 4),
            "exit_slippage_bps": round(exit_slip, 4),
            "expected_slippage_bps": round(expected_slip, 4),
            "slippage_ratio": round(worst_slip / max(0.5, expected_slip), 2),
            "partial_fill_ratio": round(filled / requested, 4) if requested > 0 else None,
            "funding_paid": round(funding_paid, 6),
            "funding_share_of_loss": (round(funding_paid / abs(pnl), 4)
                                      if pnl < 0 and funding_paid else 0.0),
            "queue_wait_ticks": round(wait, 1),
        }
        evidence = {
            "pnl": pnl, "entry_slippage_bps": entry_slip,
            "exit_slippage_bps": exit_slip,
            "expected_slippage_bps": expected_slip,
            "funding_paid": funding_paid, "filled_qty": filled,
            "requested_qty": requested, "queue_wait_ticks": wait,
            "regime_entry": regime, "regime_exit": regime_exit,
            "overconfident": overconfident, "ood": ctx["ood"],
            "misleading_signals": ctx["misleading_signals"],
            "p_stated": p,
        }
        primary, reasons = classify_loss(evidence)
        analysis = LossAnalysis(
            trade_id=str(trade_id), symbol=str(ctx.get("symbol", "")),
            side=int(ctx.get("side") or 0),
            open_ts=float(ctx.get("open_ts") or 0.0),
            close_ts=float(close.get("close_ts") or 0.0),
            day=event_day(float(close.get("close_ts") or 0.0)),
            pnl=pnl, entry_price=float(ctx.get("entry_price") or 0.0),
            exit_price=float(close.get("exit_price") or 0.0),
            qty=filled, requested_qty=requested,
            reason=str(close.get("reason") or ""),
            head=head, p_stated=p,
            calibration_state=dict(ctx.get("calibration_state") or {}),
            regime_entry=regime, regime_exit=regime_exit,
            regime_changed=(regime != "UNKNOWN" and regime_exit != "UNKNOWN"
                            and regime != regime_exit),
            ood=ctx["ood"], ood_unknown=ctx["ood_unknown"],
            ood_features=list(ctx["ood_features"]),
            misleading_signals=list(ctx["misleading_signals"]),
            overconfident=overconfident, bucket=bucket_info,
            execution=execution, detector_type=det,
            detector_base_rate=det_info, primary_class=primary,
            class_reasons=reasons,
            data_provenance=self.data_provenance)
        self.analyses.append(analysis)
        return analysis

    def size_multiplier(self) -> float:
        return SafeUpdater.loss_multiplier(self.consecutive_losses)

    # ------------------------------------------------------------ persistence
    def state_dict(self) -> dict:
        return {"version": 1, "data_provenance": self.data_provenance,
                "open_trades": {k: dict(v) for k, v in self.open_trades.items()},
                "analyses": [a.to_dict() for a in self.analyses],
                "consecutive_losses": self.consecutive_losses,
                "n_trades": self.n_trades, "n_losses": self.n_losses,
                "feat_n": dict(self._feat_n), "feat_mean": dict(self._feat_mean),
                "feat_m2": dict(self._feat_m2),
                "win_contrib": {k: list(v) for k, v in self._win_contrib.items()},
                "buckets": [[list(k), v] for k, v in self.buckets.items()],
                "head_stats": {k: list(v) for k, v in self.head_stats.items()},
                "regime_stats": {k: list(v) for k, v in self.regime_stats.items()},
                "detector_stats": {k: list(v) for k, v in self.detector_stats.items()},
                "updater": self.updater.state_dict()}

    @classmethod
    def from_state(cls, d: dict) -> "LossAnalyzer":
        obj = cls(data_provenance=d.get("data_provenance", "synthetic"))
        obj.open_trades = {str(k): dict(v)
                           for k, v in (d.get("open_trades") or {}).items()}
        obj.analyses = [LossAnalysis.from_dict(a)
                        for a in (d.get("analyses") or [])]
        obj.consecutive_losses = int(d.get("consecutive_losses", 0))
        obj.n_trades = int(d.get("n_trades", 0))
        obj.n_losses = int(d.get("n_losses", 0))
        obj._feat_n = {str(k): int(v) for k, v in (d.get("feat_n") or {}).items()}
        obj._feat_mean = {str(k): float(v) for k, v in (d.get("feat_mean") or {}).items()}
        obj._feat_m2 = {str(k): float(v) for k, v in (d.get("feat_m2") or {}).items()}
        obj._win_contrib = {str(k): [float(x) for x in v]
                            for k, v in (d.get("win_contrib") or {}).items()}
        obj.buckets = {(str(k[0]), str(k[1]), str(k[2])): [int(v[0]), int(v[1])]
                       for k, v in (d.get("buckets") or [])}
        for attr, key in (("head_stats", "head_stats"),
                          ("regime_stats", "regime_stats"),
                          ("detector_stats", "detector_stats")):
            setattr(obj, attr, {str(k): [int(v[0]), int(v[1]), float(v[2])]
                                for k, v in (d.get(key) or {}).items()})
        if d.get("updater") is not None:
            obj.updater = SafeUpdater.from_state(d["updater"])
        return obj


# ------------------------------------------------------------ monitoring aggregates
class LossMonitor:
    """Aggregates LossAnalysis records (and matured trade outcomes) into
    the monitoring view: loss rate vs expected rate per head / regime /
    detector type, overconfidence trend, execution-cost trend. Feeds the
    existing CalibrationMonitor demotion path via
    ``demotion_candidates`` — the LOSS agent reports candidates and
    QUANT demotes; the monitor never demotes anything itself."""

    def __init__(self):
        self.analyses: list[LossAnalysis] = []
        # (head) -> [n_trades, n_losses, sum_stated_p]; same shape per regime / detector.
        self.head: dict[str, list] = {}
        self.regime: dict[str, list] = {}
        self.detector: dict[str, list] = {}
        # Trend series: (day, head, mean_stated_p - realized_freq) and
        # (day, mean slippage ratio, mean funding share).
        self.overconfidence_series: list[dict] = []
        self.execution_series: list[dict] = []

    def ingest(self, analysis: LossAnalysis) -> None:
        """Record one LossAnalysis. The loss-rate tables are NOT touched
        here — they are fed once per closed trade (winner or loser) by
        ``ingest_outcome``; counting losses again here would double
        them."""
        self.analyses.append(analysis)

    def ingest_outcome(self, head: str, regime: str, detector: str,
                       p_stated: float | None, won: bool) -> None:
        """Count a matured trade outcome (winner or loser) so loss
        rates are rates over ALL trades, not over losses only."""
        for table, key in ((self.head, head), (self.regime, regime),
                           (self.detector, detector)):
            row = table.setdefault(key, [0, 0, 0.0])
            row[0] += 1
            if not won:
                row[1] += 1
            if p_stated is not None:
                row[2] += float(p_stated)

    @staticmethod
    def _rate_row(row: list) -> dict:
        n, losses, sum_p = row
        mean_p = sum_p / n if n else None
        return {"n": n, "losses": losses,
                "loss_rate": round(losses / n, 4) if n else None,
                "mean_stated_p": round(mean_p, 4) if mean_p is not None else None,
                "expected_loss_rate": (round(1 - mean_p, 4)
                                       if mean_p is not None else None),
                "excess": (round(losses / n - (1 - mean_p), 4)
                           if n and mean_p is not None else None)}

    def head_rates(self) -> dict:
        return {k: self._rate_row(v) for k, v in self.head.items()}

    def regime_rates(self) -> dict:
        return {k: self._rate_row(v) for k, v in self.regime.items()}

    def detector_rates(self) -> dict:
        return {k: self._rate_row(v) for k, v in self.detector.items()}

    def heads_exceeding_expectation(self, min_n: int = DEMOTE_MIN_N,
                                    excess: float = DEMOTE_EXCESS) -> list[dict]:
        """Heads whose realized loss rate persistently exceeds the rate
        their stated probabilities imply. Sorted by excess, worst first."""
        out = []
        for head, row in self.head.items():
            r = self._rate_row(row)
            if r["n"] >= min_n and r["excess"] is not None and r["excess"] >= excess:
                out.append({"head": head, **r})
        return sorted(out, key=lambda d: -d["excess"])

    def detectors_exceeding_expectation(self, min_n: int = 10,
                                       excess: float = DEMOTE_EXCESS) -> list[dict]:
        out = []
        for det, row in self.detector.items():
            r = self._rate_row(row)
            if r["n"] >= min_n and r["excess"] is not None and r["excess"] >= excess:
                out.append({"detector_type": det, **r})
        return sorted(out, key=lambda d: -d["excess"])

    def demotion_candidates(self) -> list[dict]:
        """Same bar as ``heads_exceeding_expectation`` — a demotion
        candidate is a head that persistently loses more than it
        claims. The candidate carries its evidence; QUANT applies the
        demotion through the existing monitor path."""
        return [{"head": c["head"], "loss_rate": c["loss_rate"],
                 "expected_loss_rate": c["expected_loss_rate"],
                 "excess": c["excess"], "n": c["n"],
                 "reason": (f"loss rate {c['loss_rate']:.2f} vs expected "
                            f"{c['expected_loss_rate']:.2f} over {c['n']} "
                            f"resolved trades")}
                for c in self.heads_exceeding_expectation()]

    def record_trends(self, day: int, analyses: list[LossAnalysis]) -> None:
        """One trend point per day from that day's analyses: mean
        overconfidence gap (stated p minus realized freq per head) and
        mean execution costs. Days with no losses record nothing —
        never a fabricated zero. Idempotent per day: a second call for
        the same day records nothing."""
        if not analyses:
            return
        if any(s["day"] == day for s in self.execution_series):
            return
        by_head: dict[str, list] = {}
        for a in analyses:
            if a.p_stated is not None:
                by_head.setdefault(a.head, []).append(a)
        for head, rows in by_head.items():
            mean_p = sum(float(a.p_stated) for a in rows) / len(rows)
            # These rows are all losses, so their realized win frequency
            # is 0 by construction; the comparable trend (stated p minus
            # the head's overall realized frequency) is computed in
            # overconfidence_trend() over ALL matured trades.
            self.overconfidence_series.append(
                {"day": day, "head": head,
                 "mean_stated_p_losses": round(mean_p, 4), "n_losses": len(rows)})
        self.execution_series.append({
            "day": day,
            "mean_slippage_ratio": round(
                sum(float(a.execution.get("slippage_ratio") or 0.0)
                    for a in analyses) / len(analyses), 2),
            "mean_funding_share": round(
                sum(float(a.execution.get("funding_share_of_loss") or 0.0)
                    for a in analyses) / len(analyses), 4),
            "n_losses": len(analyses)})

    def overconfidence_trend(self) -> list[dict]:
        """Per head: mean stated p minus realized win frequency over
        ALL matured trades (not just losses) — positive means the head
        states more confidence than it realizes."""
        out = []
        for head, row in self.head.items():
            n, losses, sum_p = row
            if n == 0:
                continue
            out.append({"head": head, "n": n,
                        "mean_stated_p": round(sum_p / n, 4),
                        "realized_freq": round((n - losses) / n, 4),
                        "gap": round(sum_p / n - (n - losses) / n, 4)})
        return sorted(out, key=lambda d: -d["gap"])

    def summary(self) -> dict:
        return {"n_losses": len(self.analyses),
                "head_rates": self.head_rates(),
                "regime_rates": self.regime_rates(),
                "detector_rates": self.detector_rates(),
                "heads_exceeding_expectation": self.heads_exceeding_expectation(),
                "detectors_exceeding_expectation": self.detectors_exceeding_expectation(),
                "overconfidence_trend": self.overconfidence_trend(),
                "execution_trend": list(self.execution_series)}

    def state_dict(self) -> dict:
        return {"analyses": [a.to_dict() for a in self.analyses],
                "head": {k: list(v) for k, v in self.head.items()},
                "regime": {k: list(v) for k, v in self.regime.items()},
                "detector": {k: list(v) for k, v in self.detector.items()},
                "overconfidence_series": list(self.overconfidence_series),
                "execution_series": list(self.execution_series)}

    @classmethod
    def from_state(cls, d: dict) -> "LossMonitor":
        obj = cls()
        obj.analyses = [LossAnalysis.from_dict(a) for a in (d.get("analyses") or [])]
        for attr, key in (("head", "head"), ("regime", "regime"),
                          ("detector", "detector")):
            setattr(obj, attr, {str(k): [int(v[0]), int(v[1]), float(v[2])]
                                for k, v in (d.get(key) or {}).items()})
        obj.overconfidence_series = list(d.get("overconfidence_series") or [])
        obj.execution_series = list(d.get("execution_series") or [])
        return obj


# ------------------------------------------------------------ daily report
def build_daily_report(day: int, analyses: list[LossAnalysis],
                       monitor: LossMonitor | None = None,
                       actions: list[dict] | None = None,
                       data_provenance: str = "synthetic") -> dict:
    """Typed per-day loss report (event-time day). The shape Stage 12
    renders — no Telegram code here. ``actions`` are the typed actions
    taken that day (demotions, damped updates), recorded by the agent."""
    counts = {c: 0 for c in CLASSES}
    for a in analyses:
        counts[a.primary_class] = counts.get(a.primary_class, 0) + 1
    worst = sorted(analyses, key=lambda a: a.pnl)[:5]
    return {
        "kind": "loss.daily_report", "day": day,
        "data_provenance": data_provenance,
        "n_losses": len(analyses),
        "total_loss": round(sum(a.pnl for a in analyses), 4),
        "counts_by_class": counts,
        "worst_losses": [a.to_dict() for a in worst],
        "heads_exceeding_expectation": (
            monitor.heads_exceeding_expectation() if monitor else []),
        "detectors_exceeding_expectation": (
            monitor.detectors_exceeding_expectation() if monitor else []),
        "overconfidence_trend": (
            monitor.overconfidence_trend() if monitor else []),
        "execution_trend": (
            [s for s in monitor.execution_series if s["day"] == day]
            if monitor else []),
        "actions_taken": list(actions or []),
    }


def render_text(report: dict) -> str:
    """Plain-text rendering of a daily loss report (Stage 12 renders
    this shape in Telegram; the text is also the human-readable form
    for logs). No Telegram API is used here."""
    lines = [f"LOSS REPORT — day {report['day']} "
             f"({report.get('data_provenance', 'synthetic')})",
             f"losses: {report['n_losses']}  "
             f"total: {report['total_loss']:.2f}"]
    counts = report["counts_by_class"]
    lines.append("by class: " + ", ".join(
        f"{c}={counts.get(c, 0)}" for c in CLASSES))
    for w in report.get("worst_losses", [])[:5]:
        lines.append(f"worst: {w['trade_id']} {w['symbol']} "
                     f"pnl={w['pnl']:.2f} class={w['primary_class']} "
                     f"head={w['head']} p={w['p_stated']} "
                     f"reason={w['reason']}")
    for h in report.get("heads_exceeding_expectation", []):
        lines.append(f"head over loss rate: {h['head']} "
                     f"loss_rate={h['loss_rate']:.2f} "
                     f"expected={h['expected_loss_rate']:.2f} n={h['n']}")
    for a in report.get("actions_taken", []):
        lines.append(f"action: {a.get('kind')}: {a.get('detail', '')}")
    return "\n".join(lines)
