"""Stage 6 — ARBITER full decision engine (Part 8), pure.

``decide_full`` is the complete Part 8 decision function BUY / SELL /
WAIT / REJECT. It consumes, when available:

- multi-horizon predictions: the PREDICTOR consensus (calibrated p_up,
  chosen horizon, all-horizons p_up, uncertainty, regime) + the QUANT
  monitor's per-horizon trust state (``trusted`` + per-regime skill);
- opportunity quality: the HUNTER candidate + the EVALUATOR evaluation
  (calibrated directional probability, expected return net of costs);
- expected net profitability: the evaluation's expected return, or the
  v0 edge formula (``core/arbiter.py`` ``decide``) when no evaluation
  exists — never a raw detection score;
- execution feasibility: the last book (walk-the-book for the intended
  size — the book must absorb at least ``min_fill_fraction`` of it at
  acceptable slippage; below that the size is unfillable and the
  decision is REJECT, not BUY);
- market regime: the consensus regime + the monitor's per-regime skill;
- model uncertainty: horizon disagreement + CI half-width + monitor trust
  + MEMORY recall base rate;
- portfolio exposure: current positions (per-symbol / total /
  correlation-adjusted) and the sizing caps.

WAIT vs REJECT (the distinction is load-bearing for the Stage 8 ledger):
- WAIT = conditions may improve (no tradeable consensus yet, evaluation
  pending, head untrusted, horizons disagree, edge below the minimum,
  book not yet seen). The setup may re-qualify on a later tick.
- REJECT = this opportunity is dead (regime STRESSED, high-impact macro
  event, strongly contradicting memory, negative net expectancy,
  unfillable at the intended size, slippage over the limit, already
  positioned in the symbol, exposure cap reached). Do not retry this
  setup.

NO SILENT DEFAULTS. Every input the function needs is either present or
named: ``missing_inputs`` lists what was absent, and the matching reason
is in ``reasons``. A missing input that is REQUIRED for the path being
decided degrades the decision to WAIT (never invent the input, never
silently assume it is fine):
- no consensus at all -> WAIT;
- a candidate with no evaluation -> WAIT (the candidate is unevaluated);
- no liquidity state -> WAIT (costs unknown);
- regime UNKNOWN / missing -> WAIT (the engine has not warmed);
- a candidate with no book -> WAIT (fillability unverified).
Inputs that are not required for the path taken are recorded as
"unchecked / deferred to SURVIVOR" and the decision proceeds ONLY on
the preserved v0 contract: a consensus-only decision with no candidate
keeps the Stage 4 behaviour (BUY when the v0 edge clears), with the
unchecked items named in the reasons — SURVIVOR still sizes, still
checks exposure, and still holds the absolute veto. The pure function
is the contract; the agent is the wiring.
"""
from __future__ import annotations

from ..arbiter import decide as decide_v0
from ..config import Config
from ..execution import walk_book
from ..sizing import size_position

TP_BPS = 40.0
SL_BPS = 25.0


def _regime_of(consensus: dict | None, regime) -> tuple[str, float]:
    """Regime (name, confidence) from the consensus, else the explicit
    regime-state argument, else UNKNOWN."""
    reg = None
    if consensus:
        reg = consensus.get("regime")
    if not reg and regime is not None:
        reg = regime
    if not reg:
        return "UNKNOWN", 0.0
    try:
        return str(reg[0]), float(reg[1])
    except (TypeError, IndexError, ValueError):
        return "UNKNOWN", 0.0


def _monitor_trust(monitor: dict | None, chosen: str | None,
                   regime_name: str) -> tuple[bool | None, dict]:
    """(trusted, detail) for the chosen head from a QUANT monitor
    payload. ``trusted`` is None when the monitor (or the head entry)
    is absent — unknown, not trusted."""
    if not monitor or not chosen:
        return None, {"note": "no monitor trust state"}
    heads = (monitor.get("heads") or {})
    entry = heads.get(chosen) or {}
    mon = entry.get("monitor") or {}
    trusted = mon.get("trusted")
    detail = {"trusted": trusted, "skill": mon.get("skill"),
              "n": mon.get("n"), "status": mon.get("status")}
    skill_by_regime = mon.get("skill_by_regime") or {}
    if regime_name in skill_by_regime:
        n_reg, skill_reg = skill_by_regime[regime_name]
        detail["regime_skill"] = {"n": n_reg, "skill": skill_reg}
    return trusted, detail


def _disagreement(consensus: dict) -> float | None:
    """Max-min p_up across horizons, from ``all_horizons`` or the
    consensus's own ``model_disagreement``. None when unknowable."""
    all_h = consensus.get("all_horizons") or {}
    if len(all_h) >= 2:
        vals = [float(v) for v in all_h.values()]
        return round(max(vals) - min(vals), 3)
    d = consensus.get("model_disagreement")
    return round(float(d), 3) if d is not None else None


def decide_full(consensus: dict | None, candidate: dict | None = None,
                evaluation: dict | None = None,
                liquidity: dict | None = None, book: dict | None = None,
                regime=None, monitor: dict | None = None,
                memory: dict | None = None, macro: dict | None = None,
                positions: dict[str, float] | None = None,
                equity: float | None = None,
                correlations=None, cfg: Config | None = None,
                tp_bps: float = TP_BPS, sl_bps: float = SL_BPS) -> dict:
    """Full Part 8 decision. ``positions`` maps symbol -> existing
    notional (absolute); None means "no position state known" (the
    exposure check is then deferred to SURVIVOR and recorded as such).
    ``equity`` None means the intended size cannot be computed here
    (SURVIVOR sizes at approval). ``book`` is {"bids": [...], "asks":
    [...], "mid": ...}. Returns the typed decision dict (see
    ``ArbiterAgent`` for the emitted shape)."""
    cfg = cfg or Config()
    ts = float((consensus or {}).get("ts") or (candidate or {}).get("ts") or 0)
    symbol = ((consensus or {}).get("symbol")
              or (candidate or {}).get("symbol") or "BTCUSDT")
    reasons: list[str] = []
    missing: list[str] = []
    regime_name, regime_conf = _regime_of(consensus, regime)
    p_up = float((consensus or {}).get("p_up", 0.5)) if consensus else 0.5

    def finish(action: str, edge: float = 0.0, intended=None,
               feasibility: dict | None = None) -> dict:
        side = 1 if action == "BUY" else -1 if action == "SELL" else 0
        return {"symbol": symbol, "ts": ts, "action": action, "side": side,
                "p_up": round(p_up, 3), "edge_bps": round(float(edge), 2),
                "reasons": list(reasons), "missing_inputs": list(missing),
                "chosen_horizon": (consensus or {}).get("chosen_horizon"),
                "uncertainty": (consensus or {}).get("uncertainty"),
                "price_ref": float((book or {}).get("mid")
                                   or (liquidity or {}).get("mid") or 0.0),
                "tp_bps": tp_bps, "sl_bps": sl_bps,
                "intended_size": intended,
                "size_range": [intended, intended] if intended else None,
                "evaluation": evaluation,
                "prediction": {"p_up": round(p_up, 3),
                               "chosen_horizon": (consensus or {}).get("chosen_horizon"),
                               "all_horizons": (consensus or {}).get("all_horizons"),
                               "uncertainty": (consensus or {}).get("uncertainty"),
                               "regime": [regime_name, regime_conf],
                               "tradeable": bool(consensus and consensus.get("tradeable")),
                               "reason": (consensus or {}).get("reason") or ""},
                "feasibility": feasibility or {"checked": False,
                                               "reason": "not checked"},
                "exposure": {"positions_known": positions is not None,
                             "positions": dict(positions or {})}}

    # 1) No consensus at all -> WAIT (nothing to decide on).
    if consensus is None:
        reasons.append("no consensus (no tradeable prediction)")
        missing.append("consensus")
        return finish("WAIT")

    # 2) Hard blockers -> REJECT.
    if regime_name == "STRESSED":
        reasons.append(f"regime STRESSED (conf {regime_conf:.2f})")
        return finish("REJECT")
    if macro and macro.get("available"):
        for ev in macro.get("events", []):
            if ev.get("impact") == "high":
                reasons.append(f"macro high-impact event: {ev.get('title')}")
                return finish("REJECT")
    # 3) Regime not yet known -> WAIT (may resolve as the engine warms).
    if regime_name not in ("QUIET", "ACTIVE"):
        reasons.append(f"regime {regime_name} (engine not warmed / not tradeable)")
        missing.append("regime")
        return finish("WAIT")
    # 4) Consensus not tradeable -> WAIT.
    if not consensus.get("tradeable"):
        reasons.append(consensus.get("reason") or "no tradeable prediction")
        return finish("WAIT")
    # 5) A candidate with no evaluation -> WAIT (unevaluated opportunity).
    if candidate is not None and evaluation is None:
        reasons.append(f"candidate {candidate.get('detection_type')} has no "
                       f"evaluation yet (opportunity.evaluated pending)")
        missing.append("evaluation")
        return finish("WAIT")
    # 6) No liquidity state -> WAIT (execution costs unknown).
    if liquidity is None:
        reasons.append("no liquidity state (spread/depth unknown)")
        missing.append("liquidity")
        return finish("WAIT")

    # 7) Net edge: the evaluation is binding when present; the v0 edge
    #    formula is the fallback when no evaluation exists.
    spread_bps = float(liquidity.get("spread_bps", 2.0))
    cost_bps = 2 * cfg.taker_fee * 1e4 + spread_bps
    act, edge = decide_v0(p_up, cfg, tp_bps, sl_bps, cost_bps)
    eval_edge = None
    if evaluation is not None:
        p_dir = evaluation.get("p_direction")
        exp_ret = evaluation.get("expected_return_bps")
        if p_dir is None:
            reasons.append(f"evaluation {evaluation.get('detection_type')}: "
                           f"not evaluable ({evaluation.get('p_reason')})")
            return finish("WAIT")
        hint_up = evaluation.get("direction_hint") == "UP"
        want_up = act == "BUY"
        if act == "WAIT":
            reasons.append(f"evaluation {evaluation.get('detection_type')}: "
                           f"no v0 edge to gate (p_up={p_up:.3f})")
            return finish("WAIT")
        if hint_up != want_up:
            reasons.append(f"evaluation {evaluation.get('detection_type')}: "
                           f"hint {'UP' if hint_up else 'DOWN'} disagrees "
                           f"with consensus {'BUY' if want_up else 'SELL'}")
            return finish("WAIT")
        if p_dir < 0.55:
            reasons.append(f"evaluation {evaluation.get('detection_type')}: "
                           f"calibrated p={p_dir:.3f} < 0.55, no edge")
            return finish("WAIT")
        if exp_ret is None:
            reasons.append(f"evaluation {evaluation.get('detection_type')}: "
                           f"no expected return stated")
            missing.append("evaluation.expected_return_bps")
            return finish("WAIT")
        eval_edge = float(exp_ret)
        if eval_edge < 0:
            reasons.append(f"evaluation {evaluation.get('detection_type')}: "
                           f"negative net expectancy {eval_edge:.1f} bps — "
                           f"opportunity dead")
            return finish("REJECT", edge=eval_edge)
        if eval_edge < cfg.min_edge_bps:
            reasons.append(f"evaluation {evaluation.get('detection_type')}: "
                           f"expected return {eval_edge:.1f} bps "
                           f"< {cfg.min_edge_bps} bps")
            return finish("WAIT", edge=eval_edge)
        edge = eval_edge
        cost_bps = float(evaluation.get("cost_bps", cost_bps))
        reasons.append(f"evaluation {evaluation.get('detection_type')}: "
                       f"calibrated p={p_dir:.3f}, expected {eval_edge:.1f} bps, "
                       f"cost {cost_bps:.1f} bps")
    elif act == "WAIT":
        edge_up = p_up * tp_bps - (1 - p_up) * sl_bps - cost_bps
        edge_dn = (1 - p_up) * tp_bps - p_up * sl_bps - cost_bps
        reasons.append(f"no net edge (p_up={p_up:.3f}, edge up {edge_up:.1f} / "
                       f"down {edge_dn:.1f} bps, cost={cost_bps:.1f} bps)")
        return finish("WAIT")

    # 8) Model uncertainty: horizon disagreement + monitor trust +
    #    per-regime skill. An untrusted head waits; it does not trade.
    disagreement = _disagreement(consensus)
    if disagreement is not None and disagreement >= cfg.max_disagreement:
        reasons.append(f"horizons disagree: p_up spread {disagreement:.3f} "
                       f">= {cfg.max_disagreement}")
        return finish("WAIT")
    chosen = consensus.get("chosen_horizon")
    trusted, trust_detail = _monitor_trust(monitor, chosen, regime_name)
    if monitor is None:
        missing.append("monitor")
        reasons.append("no monitor trust state (chosen head trust unchecked)")
    elif trusted is False:
        reasons.append(f"chosen head {chosen} not trusted by the calibration "
                       f"monitor (skill {trust_detail.get('skill')})")
        return finish("WAIT")
    elif trusted is None:
        reasons.append(f"no monitor entry for chosen head {chosen} "
                       f"(trust unknown)")
    reg_skill = trust_detail.get("regime_skill")
    if reg_skill and reg_skill.get("n", 0) >= 20 \
            and reg_skill.get("skill") is not None and reg_skill["skill"] < 0:
        reasons.append(f"chosen head skill negative in regime {regime_name} "
                       f"({reg_skill['skill']:.3f} on {reg_skill['n']} labels)")
        return finish("WAIT")
    if disagreement is not None:
        reasons.append(f"horizon disagreement {disagreement:.3f}")

    # 9) Memory contradiction (strong only, with enough neighbours) -> REJECT.
    mem = memory
    if mem and mem.get("base_rate") is not None and mem.get("n_neighbours", 0) >= 10:
        br = float(mem["base_rate"])
        if act == "BUY" and br < 0.35:
            reasons.append(f"memory contradicts: base_rate {br:.2f} on "
                           f"{mem['n_neighbours']} neighbours")
            return finish("REJECT")
        if act == "SELL" and br > 0.65:
            reasons.append(f"memory contradicts: base_rate {br:.2f} on "
                           f"{mem['n_neighbours']} neighbours")
            return finish("REJECT")
    elif mem and mem.get("base_rate") is not None:
        reasons.append(f"memory base_rate {float(mem['base_rate']):.2f} "
                       f"({mem.get('n_neighbours', 0)} neighbours, "
                       f"too few to veto)")

    # 10) Exposure + intended size. Already positioned in the symbol is a
    #     REJECT (one position per symbol); a sizing block for any other
    #     reason is a REJECT too — the opportunity cannot be taken as
    #     sized. A sized-down (capped) qty is fine: the decision carries it.
    intended = None
    if positions is not None and symbol in positions and abs(positions[symbol]) > 0:
        reasons.append(f"already positioned in {symbol} "
                       f"(notional {abs(positions[symbol]):.2f})")
        return finish("REJECT")
    if equity is not None:
        stop_dist = abs(float((book or {}).get("mid")
                              or liquidity.get("mid") or 0.0)) * sl_bps / 1e4
        mid = float((book or {}).get("mid") or liquidity.get("mid") or 0.0)
        if mid <= 0 or stop_dist <= 0:
            reasons.append("cannot size: no price reference for stop distance")
            missing.append("price_ref")
            return finish("WAIT")
        sized = size_position(equity, mid, stop_dist,
                              risk_per_trade=cfg.max_risk_per_trade,
                              max_leverage=cfg.max_leverage,
                              max_symbol_exposure=cfg.max_symbol_exposure,
                              max_total_exposure=cfg.max_total_exposure,
                              max_correlated_exposure=cfg.max_correlated_exposure,
                              symbol=symbol, positions=dict(positions or {}),
                              correlations=correlations)
        if sized["blocked"] or sized["qty"] <= 0:
            reasons.append("sizing blocked: " + "; ".join(sized["reasons"]))
            return finish("REJECT")
        intended = sized["qty"]
        for cap in sized["caps_applied"]:
            reasons.append(f"size cap: {cap}")
        reasons.append(f"intended size {intended} "
                       f"(notional {sized['notional']:.2f})")
    else:
        missing.append("equity")
        reasons.append("no equity/position state: intended size deferred to "
                       "SURVIVOR (it sizes at approval)")
    if positions is None:
        missing.append("positions")
        reasons.append("no position state known: exposure check deferred to "
                       "SURVIVOR (it enforces exposure at approval)")

    # 11) Execution feasibility: walk the book for the intended size.
    #     The book must absorb at least ``min_fill_fraction`` of it at
    #     acceptable slippage — a partial fill of the rest is a modeled
    #     execution outcome (Stage 7), but a book that cannot absorb
    #     even half the size cannot take the trade: REJECT, not BUY.
    feasibility: dict = {"checked": False, "reason": "not checked"}
    if book and book.get("bids") and book.get("asks"):
        levels = book["asks"] if act == "BUY" else book["bids"]
        mid = float(book.get("mid") or liquidity.get("mid") or 0.0)
        if intended is not None and intended > 0 and mid > 0:
            filled, avg_px = walk_book(levels, intended)
            slip = abs(avg_px - mid) / mid * 1e4 if filled > 0 else float("inf")
            frac = filled / intended if intended > 0 else 0.0
            feasibility = {"checked": True, "filled_qty": round(filled, 6),
                           "intended_qty": intended,
                           "fill_fraction": round(frac, 3),
                           "avg_px": round(avg_px, 6),
                           "slippage_bps": round(slip, 2) if slip != float("inf") else None}
            if frac + 1e-12 < cfg.min_fill_fraction:
                reasons.append(f"unfillable: book fills {filled:.4f} of "
                               f"intended {intended:.4f} ({frac:.0%} < "
                               f"{cfg.min_fill_fraction:.0%} minimum) "
                               f"({'asks' if act == 'BUY' else 'bids'})")
                return finish("REJECT", edge=edge, intended=intended,
                              feasibility=feasibility)
            if slip > cfg.max_slippage_bps:
                reasons.append(f"slippage {slip:.1f} bps for intended size "
                               f"> {cfg.max_slippage_bps} bps limit")
                return finish("REJECT", edge=edge, intended=intended,
                              feasibility=feasibility)
            reasons.append(f"feasible: book fills {filled:.4f} of {intended:.4f} "
                           f"({frac:.0%}) @ {avg_px:.4f} "
                           f"(slippage {slip:.2f} bps)")
        else:
            feasibility = {"checked": False,
                           "reason": "no intended size (no equity state): "
                                     "feasibility deferred to SURVIVOR"}
            reasons.append("feasibility unchecked: no intended size "
                           "(SURVIVOR re-checks at approval)")
    elif candidate is not None or evaluation is not None:
        reasons.append("no book: execution feasibility unverified")
        missing.append("book")
        return finish("WAIT", edge=edge, intended=intended)
    else:
        feasibility = {"checked": False,
                       "reason": "no book seen: feasibility unchecked"}
        reasons.append("feasibility unchecked (no book seen)")

    # 12) Opportunity support (informational — HUNTER scores are raw,
    #     not probabilities; agreement strengthens the record only).
    if candidate is not None:
        reasons.append(f"hunter agrees: {candidate.get('detection_type')} "
                       f"score {candidate.get('raw_score')} "
                       f"hint {candidate.get('direction_hint')}")
    else:
        reasons.append("no hunter candidate this tick")
    reasons.append(f"edge {edge:.1f} bps at p_up={p_up:.3f} "
                   f"(horizon {chosen})")
    return finish(act, edge=edge, intended=intended, feasibility=feasibility)
