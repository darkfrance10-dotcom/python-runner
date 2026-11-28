"""Stage 5 — Evaluation layer (Part 5), separate from detection.

For every HUNTER candidate, ``Evaluator.evaluate`` computes:

- **directional probability** — CALIBRATED, from the Stage 3
  multi-horizon engine (the PREDICTOR consensus ``p_up``), NEVER the raw
  detection score. A high model score != high probability of success.
  No tradeable consensus -> no probability is stated (``None`` + reason),
  never a made-up 0.5.
- **expected return** — ``p * TP - (1 - p) * SL - costs`` in bps
  (TP/SL are the ARBITER defaults, 40 / 25 bps, unless overridden).
- **expected adverse / favorable excursion (MAE / MFE), time to target,
  probability of invalidation** — from MEASURED historical outcomes
  (``OutcomeStore``, resolved only from later prices). Where no outcomes
  exist yet — the honest state of this system, which has no real recorded
  data and only synthetic runs so far — the evaluator reports
  ``"insufficient_history"`` for those fields rather than inventing
  numbers from an assumed distribution.
- **execution costs** — round-trip taker fees + the walk-the-book
  slippage of the execution model (``core/execution.py`` ``walk_book``)
  for the evaluated size, measured against the live snapshot book.
  The slippage leg subsumes crossing the spread, so the spread is NOT
  added on top of it; with no book available the cost falls back to
  fees + spread and says so.
- **risk/reward** — TP/SL ratio plus the net expectancy above.
- **model uncertainty** — disagreement across horizons (consensus
  ``all_horizons`` spread) + the prediction's confidence-interval
  half-width + the calibration monitor's trust verdict for the chosen
  head.

Calibration path: the evaluator owns a Stage 3 Platt calibrator
(``core/calibration.py``) trained ONLY on raw consensus probabilities
stored at candidate time with their matured labels (``OutcomeStore``
feeds it via ``record_outcome``). ``recalibrated_p`` is the Platt
mapping once fitted (>= 300 resolved outcomes); before that it is the
identity and the evaluator says so. ``reliability()`` is the
calibration-curve check used by the tests: stated probability vs
observed outcome frequency per bucket on synthetic scenarios with
known base rates — a curve, not a single number.
"""
from __future__ import annotations

import math

from ..calibration import Platt
from ..config import Config
from ..execution import walk_book

TP_BPS = 40.0
SL_BPS = 25.0
MIN_HISTORY = 20  # resolved outcomes needed before MAE/MFE are quoted


def execution_cost_bps(book_levels: list | None, side: int, qty: float,
                       taker_fee: float, spread_bps: float, mid: float):
    """Round-trip execution cost in bps for a market order of ``qty``.

    Returns (cost_bps, detail). With a book, the entry leg walks the
    book (``walk_book`` — the execution model) and the slippage vs mid
    is the cost of crossing the spread + depth; the exit leg is charged
    at the same slippage (symmetric, stated assumption) plus round-trip
    taker fees. With no book, the fallback is fees + spread, flagged
    in ``detail["book"]`` as "missing".
    """
    fees_bps = 2.0 * taker_fee * 1e4
    if not book_levels or mid <= 0 or qty <= 0:
        return (round(fees_bps + spread_bps, 3),
                {"fees_bps": round(fees_bps, 3),
                 "slippage_bps": round(spread_bps, 3),
                 "book": "missing (fees + spread fallback)"})
    filled, px = walk_book(book_levels, qty)
    if filled <= 0:
        return (round(fees_bps + spread_bps, 3),
                {"fees_bps": round(fees_bps, 3),
                 "slippage_bps": round(spread_bps, 3),
                 "book": "empty (fees + spread fallback)"})
    # Entry slippage vs mid, in bps; the exit leg pays the same again.
    slip_one_way = abs(px - mid) / mid * 1e4
    cost = fees_bps + 2.0 * slip_one_way
    return (round(cost, 3),
            {"fees_bps": round(fees_bps, 3),
             "slippage_bps": round(2.0 * slip_one_way, 3),
             "fill_px": round(px, 6), "filled": round(filled, 6),
             "book": "walked"})


def reliability(pairs: list, n_bins: int = 5) -> dict:
    """Calibration-curve check: [(stated_p, outcome 0/1), ...] -> per-bucket
    (mean stated p, observed frequency, n) + max deviation + Brier skill
    vs a 0.5 baseline. A calibrated evaluator has observed ≈ stated in
    every bucket with enough samples."""
    if not pairs:
        return {"buckets": [], "max_deviation": None, "brier_skill": None,
                "n": 0}
    buckets: dict[int, list] = {}
    for p, y in pairs:
        buckets.setdefault(min(n_bins - 1, int(float(p) * n_bins)), []).append((float(p), float(y)))
    out = []
    max_dev = 0.0
    for i in sorted(buckets):
        rows = buckets[i]
        mean_p = sum(p for p, _ in rows) / len(rows)
        obs = sum(y for _, y in rows) / len(rows)
        out.append({"bin": [round(i / n_bins, 2), round((i + 1) / n_bins, 2)],
                    "n": len(rows), "mean_p": round(mean_p, 4),
                    "observed": round(obs, 4),
                    "deviation": round(abs(mean_p - obs), 4)})
        max_dev = max(max_dev, abs(mean_p - obs))
    brier = sum((p - y) ** 2 for p, y in pairs) / len(pairs)
    brier_base = sum((0.5 - y) ** 2 for _, y in pairs) / len(pairs)
    skill = 1.0 - brier / brier_base if brier_base > 0 else 0.0
    return {"buckets": out, "max_deviation": round(max_dev, 4),
            "brier_skill": round(skill, 4), "n": len(pairs)}


class OutcomeStore:
    """Measured outcomes of evaluated candidates, resolved only from
    later prices (never from the future at record time).

    Each record tracks the price path after entry: MAE (worst adverse
    move, bps), MFE (best favorable move, bps), time to target (ticks,
    None when the target was never hit before maturity), and whether
    the invalidation level (entry ∓ SL) was hit. ``summary()`` quotes
    empirical means ONLY when >= MIN_HISTORY outcomes are resolved;
    before that every excursion field is ``None`` with
    ``insufficient_history: True`` — no assumed distribution, no
    invented numbers.
    """

    def __init__(self, horizon_ticks: int = 30, tp_bps: float = TP_BPS,
                 sl_bps: float = SL_BPS):
        self.horizon_ticks = horizon_ticks
        self.tp_bps = tp_bps
        self.sl_bps = sl_bps
        self._pending: list[dict] = []
        self.resolved: list[dict] = []

    def record(self, candidate_id: str, symbol: str, ts: float, entry_mid: float,
               direction: str, p_direction: float | None) -> dict:
        rec = {"id": candidate_id, "symbol": symbol, "ts": float(ts),
               "entry": float(entry_mid), "direction": direction,
               "p": p_direction, "side": 1 if direction == "UP" else -1,
               "mae_bps": 0.0, "mfe_bps": 0.0,
               "time_to_target": None, "invalidated": False,
               "resolved": False}
        self._pending.append(rec)
        return rec

    def update(self, symbol: str, ts: float, mid: float) -> list[dict]:
        """Feed a later mid: update running excursions, resolve records
        whose horizon has matured or whose target/stop was hit.
        Returns the records resolved by this call."""
        done = []
        for rec in list(self._pending):
            if rec["symbol"] != symbol:
                continue
            signed_bps = rec["side"] * (mid - rec["entry"]) / rec["entry"] * 1e4
            rec["mfe_bps"] = max(rec["mfe_bps"], signed_bps)
            rec["mae_bps"] = min(rec["mae_bps"], signed_bps)
            if rec["time_to_target"] is None and signed_bps >= self.tp_bps:
                rec["time_to_target"] = int(ts - rec["ts"])
            if signed_bps <= -self.sl_bps:
                rec["invalidated"] = True
            if ts - rec["ts"] >= self.horizon_ticks or rec["invalidated"] \
                    or rec["time_to_target"] is not None:
                rec["resolved"] = True
                # Directional label for calibration: did the price end up
                # in the predicted direction at resolution? (final signed
                # move > 0). Stored, never recomputed from the future.
                rec["final_bps"] = round(signed_bps, 2)
                rec["y_direction"] = 1 if signed_bps > 0 else 0
                self._pending.remove(rec)
                self.resolved.append(rec)
                done.append(rec)
        return done

    def n_resolved(self) -> int:
        return len(self.resolved)

    # ------------------------------------------------------------ persistence (Stage 8)
    def state_dict(self) -> dict:
        return {"version": 1, "horizon_ticks": self.horizon_ticks,
                "tp_bps": self.tp_bps, "sl_bps": self.sl_bps,
                "pending": list(self._pending),
                "resolved": list(self.resolved)}

    @classmethod
    def from_state(cls, d: dict) -> "OutcomeStore":
        obj = cls(horizon_ticks=d.get("horizon_ticks", 30),
                  tp_bps=d.get("tp_bps", TP_BPS),
                  sl_bps=d.get("sl_bps", SL_BPS))
        obj._pending = [dict(r) for r in d.get("pending", [])]
        obj.resolved = [dict(r) for r in d.get("resolved", [])]
        return obj

    def summary(self) -> dict:
        """Empirical excursion statistics, or insufficient-history."""
        n = len(self.resolved)
        if n < MIN_HISTORY:
            return {"n_resolved": n, "insufficient_history": True,
                    "mae_bps": None, "mfe_bps": None,
                    "mean_time_to_target": None, "invalidation_rate": None,
                    "note": (f"only {n} resolved outcome(s); need "
                             f">={MIN_HISTORY} before MAE/MFE/time-to-target/"
                             "invalidation are quoted")}
        mae = sum(-r["mae_bps"] for r in self.resolved) / n  # adverse magnitude
        mfe = sum(r["mfe_bps"] for r in self.resolved) / n
        hit = [r["time_to_target"] for r in self.resolved
               if r["time_to_target"] is not None]
        inv = sum(1 for r in self.resolved if r["invalidated"]) / n
        return {"n_resolved": n, "insufficient_history": False,
                "mae_bps": round(mae, 2), "mfe_bps": round(mfe, 2),
                "mean_time_to_target": (round(sum(hit) / len(hit), 1)
                                        if hit else None),
                "n_target_hit": len(hit),
                "invalidation_rate": round(inv, 4),
                "note": f"empirical, {n} resolved outcomes (synthetic unless noted)"}


class Evaluator:
    """Per-candidate evaluation. Stateless except for the outcome store
    and the Platt recalibrator (both fed only by matured outcomes)."""

    def __init__(self, cfg: Config | None = None, tp_bps: float = TP_BPS,
                 sl_bps: float = SL_BPS, qty: float = 0.1,
                 horizon_ticks: int = 30):
        self.cfg = cfg or Config()
        self.tp_bps, self.sl_bps = tp_bps, sl_bps
        self.qty = qty
        self.outcomes = OutcomeStore(horizon_ticks=horizon_ticks,
                                     tp_bps=tp_bps, sl_bps=sl_bps)
        # Platt on candidate outcomes: min 300 samples, refit every 100.
        # Trained ONLY on raw consensus p stored at candidate time.
        self.platt = Platt(min_samples=300, refit_every=100)
        self._calibration_pairs: list[tuple] = []  # (stated p, y)

    # ------------------------------------------------------------ core
    def evaluate(self, candidate: dict, consensus: dict | None = None,
                 liquidity: dict | None = None, book: dict | None = None,
                 memory: dict | None = None, monitor: dict | None = None,
                 regime: tuple | list | None = None) -> dict:
        """Evaluate one HUNTER candidate. ``consensus`` is the PREDICTOR
        consensus dict (calibrated p_up, all_horizons, uncertainty,
        tradeable); ``book`` is {"bids": [...], "asks": [...], "mid": ...}
        for the cost walk; ``liquidity`` carries spread_bps."""
        symbol = candidate["symbol"]
        ts = float(candidate["ts"])
        direction = candidate["direction_hint"]
        raw_score = float(candidate.get("raw_score", 0.0))

        # --- directional probability: calibrated consensus ONLY --------
        p_direction = None
        p_reason = ""
        if consensus is None:
            p_reason = "no consensus available"
        elif not consensus.get("tradeable"):
            p_reason = (f"consensus not tradeable: "
                        f"{consensus.get('reason') or 'no live head'}")
        else:
            p_up = float(consensus["p_up"])
            p_direction = round(p_up if direction == "UP" else 1.0 - p_up, 4)
            p_reason = (f"calibrated p_up={p_up:.3f} from consensus "
                        f"({consensus.get('chosen_horizon')}); raw detection "
                        f"score {raw_score:.3f} is NOT a probability")
        # Platt recalibration of candidate outcomes, once fitted.
        p_recal = None
        if p_direction is not None and self.platt.version > 0:
            p_recal = round(self.platt.apply(p_direction), 4)

        # --- execution costs (execution model) -------------------------
        spread_bps = float((liquidity or {}).get("spread_bps", 2.0))
        mid = float((book or {}).get("mid") or (liquidity or {}).get("mid") or 0.0)
        levels = None
        if book:
            levels = book["asks"] if direction == "UP" else book["bids"]
        cost_bps, cost_detail = execution_cost_bps(
            levels, 1 if direction == "UP" else -1, self.qty,
            self.cfg.taker_fee, spread_bps, mid)

        # --- expected return / risk-reward -----------------------------
        expected_bps = None
        if p_direction is not None:
            p = p_recal if p_recal is not None else p_direction
            expected_bps = round(p * self.tp_bps
                                 - (1 - p) * self.sl_bps - cost_bps, 2)
        rr = round(self.tp_bps / self.sl_bps, 2)

        # --- excursions / time-to-target / invalidation: measured only --
        hist = self.outcomes.summary()

        # --- model uncertainty -----------------------------------------
        all_h = (consensus or {}).get("all_horizons") or {}
        disagreement = None
        if len(all_h) >= 2:
            disagreement = round(max(all_h.values()) - min(all_h.values()), 3)
        ci_half = (consensus or {}).get("uncertainty")
        trusted = None
        if monitor and isinstance(monitor, dict):
            heads = monitor.get("heads") or {}
            chosen = (consensus or {}).get("chosen_horizon")
            if chosen and chosen in heads:
                trusted = heads[chosen].get("monitor", {}).get("trusted")
        uncertainty = {
            "disagreement_across_horizons": disagreement,
            "ci_half_width": ci_half,
            "chosen_head_trusted": trusted,
            "note": ("disagreement = max-min p_up across horizons; "
                     "None when fewer than two heads forecast")}

        mem_rate = (memory or {}).get("base_rate")
        ev = {
            "symbol": symbol, "ts": ts,
            "detection_type": candidate["detection_type"],
            "direction_hint": direction,
            "raw_score": raw_score,
            "p_direction": p_direction,
            "p_direction_recalibrated": p_recal,
            "p_reason": p_reason,
            "platt_version": self.platt.version,
            "expected_return_bps": expected_bps,
            "expected_mae_bps": hist["mae_bps"],
            "expected_mfe_bps": hist["mfe_bps"],
            "expected_time_to_target_ticks": hist["mean_time_to_target"],
            "invalidation_probability": hist["invalidation_rate"],
            "history": {"n_resolved": hist["n_resolved"],
                        "insufficient_history": hist["insufficient_history"],
                        "note": hist["note"]},
            "cost_bps": cost_bps,
            "cost_detail": cost_detail,
            "risk_reward": rr,
            "tp_bps": self.tp_bps, "sl_bps": self.sl_bps,
            "uncertainty": uncertainty,
            "memory_base_rate": mem_rate,
            "memory_n_neighbours": (memory or {}).get("n_neighbours"),
            "regime": list(regime) if regime else None,
            "evaluable": p_direction is not None,
        }
        # Register the outcome to be resolved from later prices (only
        # when we stated a probability and know the entry mid).
        if p_direction is not None and mid > 0:
            cid = f"{symbol}:{ts}:{candidate['detection_type']}"
            self.outcomes.record(cid, symbol, ts, mid, direction, p_direction)
        return ev

    def record_outcome(self, p_stated: float, y: int) -> None:
        """Feed one matured candidate outcome (raw p stored at candidate
        time, label 0/1) to the Platt recalibrator and the calibration
        record. Labels come only from later prices."""
        self.platt.add_raw(float(p_stated), int(y))
        self._calibration_pairs.append((float(p_stated), int(y)))

    def calibration_report(self) -> dict:
        """Calibration curve of stated candidate probabilities vs observed
        outcomes (see ``reliability``). Empty until outcomes exist."""
        rep = reliability(self._calibration_pairs)
        rep["platt_version"] = self.platt.version
        rep["platt_a_b"] = [round(self.platt.a, 3), round(self.platt.b, 3)]
        return rep

    # ------------------------------------------------------------ persistence (Stage 8)
    def state_dict(self) -> dict:
        """Outcome store + Platt recalibrator + calibration pairs: the
        EVALUATOR's learned state. Pending (unresolved) outcomes are
        part of it — dropping them at a relay would lose the MAE/MFE
        history of candidates evaluated just before the restart."""
        return {"version": 1, "tp_bps": self.tp_bps, "sl_bps": self.sl_bps,
                "qty": self.qty,
                "horizon_ticks": self.outcomes.horizon_ticks,
                "outcomes": self.outcomes.state_dict(),
                "platt": self.platt.state_dict(),
                "calibration_pairs": [list(p)
                                      for p in self._calibration_pairs]}

    @classmethod
    def from_state(cls, d: dict, cfg: Config | None = None) -> "Evaluator":
        obj = cls(cfg=cfg, tp_bps=d.get("tp_bps", TP_BPS),
                  sl_bps=d.get("sl_bps", SL_BPS), qty=d.get("qty", 0.1),
                  horizon_ticks=d.get("horizon_ticks", 30))
        if d.get("outcomes") is not None:
            obj.outcomes = OutcomeStore.from_state(d["outcomes"])
        if d.get("platt") is not None:
            from ..calibration import Platt
            obj.platt = Platt.from_state(d["platt"])
        obj._calibration_pairs = [(float(p), int(y))
                                  for p, y in d.get("calibration_pairs", [])]
        return obj
