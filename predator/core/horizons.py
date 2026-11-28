"""Multi-horizon prediction engine (Stage 3, Part 7).

One online-logit head per horizon, per symbol (the audit's pooled-model
finding, F-08: heads are per-symbol, features are notional-normalized
z-scores). The four horizons are:

- very_short: 30 ticks  (~30 s)
- short:      300 ticks (300 s / 5 min)
- intraday:   900 ticks (15 min)
- multi_hour: 3600 ticks (1 h)

All heads share the LPI v1 feature layer (``core/lpi.py`` — flow / return /
imbalance / flow-ret + Hawkes, kept by Stage 2 evidence) and, when enabled,
the perps feature layer (``core/perps.py``). Each head trains ONLY on labels
matured at ITS horizon — one pending queue per head, the no-lookahead
discipline from Stage 2 (a 3600-tick label is learned from only after 3600
ticks, even though the 30-tick head has learned hundreds by then).

Each ``step`` returns one ``Prediction`` per head (or None before the
feature window warms up). A prediction contains everything Part 7 asks
for: direction, calibrated probability, confidence interval, expected
move, horizon, invalidating conditions, supporting evidence (top
contributing features with weights), model disagreement (spread across
heads), and an uncertainty estimate. No false precision: probabilities are
rounded to 3 decimals, intervals are honest (they widen when the
overlap-adjusted effective n is small), and the expected move is an EWMA
of realized |moves| at that horizon, not a point forecast dressed up.

GRACEFUL DEGRADATION: a head with insufficient matured labels is
observe-only (``status == "observe_only"``, ``warmed_up == False``) and
never emits a tradeable signal; a head whose calibration monitor demotes
it is observe-only too. ``tradeable(pred)`` is the single gate callers
must use — a prediction object is data, not permission.

REGIME CONTEXT: ``step(t, regime=...)`` accepts a (name, confidence) pair
from ``core/regime.py``. The regime is carried into the prediction's
supporting evidence and invalidation conditions, and the calibration
monitor tracks skill per regime (regime-conditional calibration).
"""
import math
from dataclasses import dataclass, field

from .lpi import LPI
from .monitoring import CalibrationMonitor
from .perps import PerpsState

HORIZONS = {"very_short": 30, "short": 300, "intraday": 900, "multi_hour": 3600}

# Per-horizon head configuration (measured, Stage 3 — see AUDIT.md §9).
# The very-short head uses a FLAT low LR (0.005) with L2 0.01: the Stage 2
# schedule (0.10 warm -> 0.02) is too hot even at h=30 — measured OOS
# calibrated skill +0.222 (Stage 2 schedule) vs +0.271 (flat 0.005, L2
# 0.01) on the same frozen protocol. The standalone LPI keeps the Stage 2
# defaults (AUDIT.md §8.4 stands as measured); the tuned values live only
# in this engine's per-head configuration.
# Longer horizons use the weak-signal configuration: the per-label signal
# is ~3x weaker (corr ~0.16 at h=300, ~0.13 at h=900), the label base rate
# is trend-dominated and drifts 0.1-0.6 across windows, so (a) the learning
# rate stays small and flat (lr=0.002 — at lr=0.02 the online logit
# overshoots and OOS skill_raw goes to -0.52; at lr=0.002 it matches batch
# logistic regression, +0.03), (b) no learned intercept (a frozen bias
# memorized from the train window's trend destroys OOS skill: -2.36 bias
# -> -0.52 raw), and (c) slope-only Platt (a stale intercept turns
# skill_cal -0.08 while skill_raw is +0.03).
LONG_HORIZON_LR = 0.002


def _head_kwargs(horizon_ticks):
    if horizon_ticks <= 30:
        return {"lr": 0.005, "lr_warm": 0.005, "l2": 0.01}
    return {"lr": LONG_HORIZON_LR, "lr_warm": LONG_HORIZON_LR, "l2": 0.01,
            "fit_intercept": False, "platt_intercept": False}


@dataclass
class Prediction:
    horizon_name: str
    horizon_ticks: int
    ts: int
    symbol: str
    direction: str  # "UP" | "DOWN" | "FLAT"
    p_up: float  # calibrated, rounded to 3 decimals (no false precision)
    p_down: float
    confidence_interval: tuple  # (lo, hi) on p_up, honest width
    expected_move_bps: float  # signed; (2p-1) * typical |move| at this horizon
    typical_move_bps: float  # EWMA of realized |move| at this horizon
    uncertainty: float  # CI half-width: 0 = certain, ~0.45 = no information
    model_disagreement: float  # max-min p_up across heads that forecast this tick
    invalidating_conditions: list = field(default_factory=list)
    supporting_evidence: list = field(default_factory=list)  # [{feature, weight, contribution}]
    regime: tuple = ("UNKNOWN", 0.0)  # (name, confidence)
    status: str = "observe_only"  # "live" | "observe_only"
    warmed_up: bool = False
    n_learned: int = 0

    def as_dict(self):
        return {"horizon": self.horizon_name, "horizon_ticks": self.horizon_ticks,
                "ts": self.ts, "symbol": self.symbol, "direction": self.direction,
                "p_up": self.p_up, "p_down": self.p_down,
                "confidence_interval": list(self.confidence_interval),
                "expected_move_bps": round(self.expected_move_bps, 2),
                "typical_move_bps": round(self.typical_move_bps, 2),
                "uncertainty": round(self.uncertainty, 3),
                "model_disagreement": round(self.model_disagreement, 3),
                "invalidating_conditions": list(self.invalidating_conditions),
                "supporting_evidence": list(self.supporting_evidence),
                "regime": list(self.regime), "status": self.status,
                "warmed_up": self.warmed_up, "n_learned": self.n_learned}


def tradeable(pred):
    """The single gate: only a warmed, live (not demoted) AND trusted head
    emits a tradeable signal. Trust means the calibration monitor has seen
    enough overlap-adjusted effective samples with positive skill and a
    significant paired t-stat (v1 gate arithmetic). Everything else is
    observe-only data."""
    return pred is not None and pred.status == "live" and pred.warmed_up


class MultiHorizonLPI:
    """One LPI head per horizon for one symbol, with per-head calibration
    monitors, expected-move tracking, and a shared perps state."""

    def __init__(self, symbol="BTCUSDT", horizons=None, warmup_labels=500,
                 use_hawkes=True, use_cusum=False, use_perps=False,
                 learn=True):
        self.symbol = symbol.upper()
        self.horizon_names = list(horizons) if horizons else list(HORIZONS)
        self.warmup_labels = warmup_labels
        self.use_perps = use_perps
        self.heads = {}
        self.monitors = {}
        self.typ_move = {}  # horizon_name -> EWMA of realized |ret_bps|
        for name in self.horizon_names:
            self.heads[name] = LPI(HORIZONS[name], learn=learn,
                                   warmup_labels=warmup_labels,
                                   use_hawkes=use_hawkes, use_cusum=use_cusum,
                                   use_perps=use_perps,
                                   **_head_kwargs(HORIZONS[name]))
            # The monitor window scales with its horizon: judging a head
            # needs ~30 INDEPENDENT labels, and independence costs one
            # horizon per label (overlap), so window = 30*horizon — 9000
            # labels at h=300, 108000 at h=3600. That is the honest
            # timescale for a 1-hour forecast: it simply cannot be judged
            # after an hour of data.
            self.monitors[name] = CalibrationMonitor(
                HORIZONS[name], window=max(1000, 30 * HORIZONS[name]))
            self.typ_move[name] = None
        self.perps = PerpsState() if use_perps else None
        self.n_ticks = 0

    # ------------------------------------------------------------ stepping
    def step(self, tick, regime=("UNKNOWN", 0.0), perps_dict=None):
        """Step all heads on one Tick. Returns {horizon_name: Prediction}
        (a head returns no entry before its feature window warms up).
        ``perps_dict`` (optional) carries that tick's perps observables
        (funding / oi / mark / liq_long / liq_short) into the shared
        PerpsState; without it the perps features stay 0.0 / unavailable.
        """
        self.n_ticks += 1
        perps_vec = None
        if self.perps is not None:
            if perps_dict is not None:
                self.perps.update_from_dict(perps_dict, tick.ts, tick.mid)
            perps_vec = self.perps.features(tick.ts)
        raw_preds = {}
        for name, head in self.heads.items():
            p = head.step(tick, perps_vec)
            if p is None:
                continue
            for row in head.drain_matured():
                self.monitors[name].observe(*row[:3], regime=regime[0])
                self._update_typ_move(name, abs(row[3]))
            raw_preds[name] = p
        if not raw_preds:
            return {}
        # Model disagreement: spread of p_up across the heads that produced
        # a forecast this tick (0.0 when fewer than two heads speak).
        ps = list(raw_preds.values())
        disagreement = (max(ps) - min(ps)) if len(ps) > 1 else 0.0
        out = {}
        for name, p in raw_preds.items():
            out[name] = self._build(name, tick, p, disagreement, regime)
        return out

    def _update_typ_move(self, name, abs_ret_bps):
        cur = self.typ_move[name]
        # EWMA, alpha 0.01: adapts to the regime's volatility without
        # chasing single prints. First observation seeds it.
        self.typ_move[name] = abs_ret_bps if cur is None else 0.99 * cur + 0.01 * abs_ret_bps

    def _build(self, name, tick, p, disagreement, regime):
        head = self.heads[name]
        mon = self.monitors[name]
        p_up = round(min(0.999, max(0.001, p)), 3)
        p_down = round(1.0 - p_up, 3)
        # Confidence interval: normal approx on p_up with the OVERLAP-
        # ADJUSTED effective n (same arithmetic as the v1 gate). Few
        # independent labels -> wide interval; that is the honest answer.
        n_eff = max(1.0, mon.n_eff)
        se = math.sqrt(p_up * (1 - p_up) / n_eff)
        half = min(0.45, max(0.02, 1.96 * se))
        lo, hi = round(max(0.01, p_up - half), 3), round(min(0.99, p_up + half), 3)
        typ = self.typ_move[name] if self.typ_move[name] is not None else 10.0
        direction = "UP" if p_up > 0.55 else "DOWN" if p_up < 0.45 else "FLAT"
        # Supporting evidence: top-3 |weight * feature| contributions.
        evidence = []
        if head.last_x is not None:
            contribs = sorted(
                ({"feature": fname, "weight": round(w, 3),
                  "contribution": round(w * v, 3)}
                 for fname, w, v in zip(head.feature_names, head.model.w, head.last_x)),
                key=lambda d: abs(d["contribution"]), reverse=True)
            evidence = contribs[:3]
        if regime[0] != "UNKNOWN":
            evidence.append({"feature": "regime", "weight": None,
                             "contribution": f"{regime[0]} (conf {regime[1]:.2f})"})
        # Invalidating conditions: what would prove this forecast wrong.
        invalid = []
        if direction == "UP":
            invalid.append(f"mid falls > {typ:.1f} bps below {tick.mid:.2f} before {name} horizon")
        elif direction == "DOWN":
            invalid.append(f"mid rises > {typ:.1f} bps above {tick.mid:.2f} before {name} horizon")
        else:
            invalid.append(f"mid moves > {typ:.1f} bps either way before {name} horizon")
        invalid.append("regime switches to STRESSED")
        if self.perps is not None and self.perps.n_available > 0:
            invalid.append("funding dislocation reverses sign")
        status = ("live" if head.warmed_up and mon.status == "live"
                  and mon.trusted() else "observe_only")
        return Prediction(horizon_name=name, horizon_ticks=head.h,
                          ts=tick.ts, symbol=self.symbol, direction=direction,
                          p_up=p_up, p_down=p_down,
                          confidence_interval=(lo, hi),
                          expected_move_bps=round((2 * p_up - 1) * typ, 2),
                          typical_move_bps=round(typ, 2),
                          uncertainty=round(half, 3),
                          model_disagreement=round(disagreement, 3),
                          invalidating_conditions=invalid,
                          supporting_evidence=evidence,
                          regime=(regime[0], round(regime[1], 3)),
                          status=status, warmed_up=head.warmed_up,
                          n_learned=head.n_learned)

    # ------------------------------------------------------------ reporting
    def skill_table(self):
        """Per-horizon OOS-style skill on resolved labels so far."""
        out = {}
        for name, head in self.heads.items():
            bs = head.brier_skill()
            out[name] = {"n": bs["n"] if bs else 0,
                         "base_rate": round(bs["base_rate"], 4) if bs else None,
                         "skill_raw": round(bs["skill_raw"], 4) if bs else None,
                         "skill_cal": round(bs["skill_cal"], 4) if bs else None,
                         "monitor": self.monitors[name].summary()}
        return out

    def freeze(self):
        for head in self.heads.values():
            head.learn = False

    # ------------------------------------------------------------ persistence
    def state_dict(self):
        return {"version": 1, "symbol": self.symbol,
                "horizon_names": list(self.horizon_names),
                "warmup_labels": self.warmup_labels,
                "use_perps": self.use_perps, "n_ticks": self.n_ticks,
                "heads": {n: h.state_dict() for n, h in self.heads.items()},
                "monitors": {n: m.state_dict() for n, m in self.monitors.items()},
                "typ_move": dict(self.typ_move),
                "perps": self.perps.state_dict() if self.perps else None}

    @classmethod
    def from_state(cls, d):
        obj = cls(symbol=d["symbol"], horizons=d["horizon_names"],
                  warmup_labels=d["warmup_labels"],
                  use_perps=d.get("use_perps", False))
        obj.n_ticks = d.get("n_ticks", 0)
        for name, hd in d["heads"].items():
            obj.heads[name] = LPI.from_state(hd)
        for name, md in d["monitors"].items():
            obj.monitors[name] = CalibrationMonitor.from_state(md)
        obj.typ_move = {n: (None if v is None else float(v))
                        for n, v in d.get("typ_move", {}).items()}
        if d.get("perps") is not None:
            obj.perps = PerpsState.from_state(d["perps"])
        return obj
