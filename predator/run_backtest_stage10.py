"""Stage 10 backtest runner (Part 12) — SYNTHETIC unless stated otherwise.

Runs the full Stage 10 suite on the deterministic synthetic generator
(no real recorded data exists yet) and writes a typed
``BacktestReport`` (JSON + text):

- walk-forward validation of the single-horizon LPI backtest
  (``core/backtest.py`` wired through ``core/backtesting.py``)
- out-of-sample evaluation on a split defined BEFORE the run
- Monte Carlo (reshuffle) over the pooled walk-forward trades
- ablation re-tests: Hawkes / CUSUM (Stage 2 harness), perps features
  (Stage 3 harness), PerpsPrior / forced-flow (Stage 3 validation)
- collinearity-capable learner benchmark (ridge + whitened ridge vs
  the current online learner, on the 9-feature perps pairs)
- parameter sensitivity: learning-rate sweep (OOS Brier skill)
- shadow head: Stage 9 SafeUpdater offsets vs the live calibration
- trust-gate re-tune procedure (recordings dir if it exists, else the
  synthetic run + the exact live-run command still needed)
- leakage / lookahead / universe guard proofs (constructed violations
  are CAUGHT, not just documented)
- regime-split metrics (QUIET / ACTIVE / STRESSED at entry)

Usage (from ``predator/``):
    python run_backtest_stage10.py [--n 12000] [--out stage10_report.json]
    python run_backtest_stage10.py --retune-only
    python run_backtest_stage10.py --quick   (smaller n, ~half the time)

PAPER only; no network; deterministic given the seeds below.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.backtest import run as bt_run
from core.backtesting import (
    UNIVERSE, BacktestReport, CostModel, ReplayUniverse,
    ShadowCalibration, assert_feature_causal, ablate_features,
    ablate_perps, check_provenance, compute_metrics, define_oos_split,
    detect_cliffs, labeled_feature_pairs, metrics_by_regime, monte_carlo,
    regime_for_ticks, retune_trust_gate, run_oos, run_walk_forward,
    sensitivity_sweep, validate_fill, FeatureProvenance, LeakageError,
    LookaheadError,
)
from core.collinear_learner import benchmark_learners
from core.config import Config
from core.forced_flow import validate as validate_forced_flow
from core.loss_analysis import SafeUpdater
from core.lpi import LPI
from core.replay import synthetic

TRAIN_SEED, TEST_SEED = 1, 2


def _enrich_trades(ledger, ticks_by_ts, cfg):
    """Add Stage 7 cost fields to ``core/backtest.py`` ledger rows.

    The ledger carries entry/exit prices and qty; fees are the exact
    two-leg taker fees (qty * price * taker_fee per leg) and slippage
    is measured against the mid AT the fill tick (entry leg + exit leg,
    signed so paying above mid on a long is a positive cost). Both are
    computed from the ticks the backtest actually ran on — never
    assumed zero.
    """
    out = []
    for row in ledger:
        open_tick = ticks_by_ts.get(row["open_ts"])
        close_tick = ticks_by_ts.get(row["close_ts"])
        fees = row["qty"] * (row["entry"] + row["exit"]) * cfg.taker_fee
        slip = 0.0
        if open_tick is not None:
            slip += row["side"] * (row["entry"] - open_tick.mid) * row["qty"]
        if close_tick is not None:
            slip += row["side"] * (close_tick.mid - row["exit"]) * row["qty"]
        out.append({**row, "fees": round(fees, 6),
                    "slippage": round(slip, 6),
                    "notional": row["qty"] * row["entry"]})
    return out


def _fit_lpi(train_ticks):
    lpi = LPI(30)
    for t in train_ticks:
        lpi.step(t)
    return lpi


def _eval_lpi(lpi, test_ticks, cfg):
    lpi.learn = False
    lpi.pending.clear()
    lpi.resolved.clear()
    rep = bt_run(test_ticks, cfg, lpi, details=True)
    ticks_by_ts = {t.ts: t for t in test_ticks}
    trades = _enrich_trades(rep["ledger"], ticks_by_ts, cfg)
    probs = [c for _, c, _ in lpi.resolved]
    labels = [int(y) for _, _, y in lpi.resolved]
    metrics = compute_metrics(trades, rep["equity_curve"],
                              cfg.initial_capital, probs=probs,
                              labels=labels)
    return {"metrics": metrics, "trades": trades,
            "equity_curve": rep["equity_curve"],
            "probs": probs, "labels": labels}


def _lr_skill(lr, n=5000):
    """OOS calibrated Brier skill of a frozen LPI trained at ``lr``."""
    lpi = LPI(30, lr=lr, lr_warm=lr)
    for t in synthetic(TRAIN_SEED, n):
        lpi.step(t)
    lpi.learn = False
    lpi.pending.clear()
    lpi.resolved.clear()
    for t in synthetic(TEST_SEED, n):
        lpi.step(t)
    bs = lpi.brier_skill()
    return {"skill": round(bs["skill_cal"], 4) if bs else None,
            "skill_raw": round(bs["skill_raw"], 4) if bs else None}


def run_full(n=12000, quick=False):
    cfg = Config()
    costs = CostModel.from_config(cfg)
    t0 = time.time()
    if quick:
        n = min(n, 8000)
    ticks = list(synthetic(TRAIN_SEED, n))
    ticks_by_ts = {t.ts: t for t in ticks}
    regimes = regime_for_ticks(ticks)
    regime_by_ts = {t.ts: r for t, r in zip(ticks, regimes)}

    # --- walk-forward (train 4000 / test 2000 / step 2000) ---
    wf = run_walk_forward(
        _fit_lpi,
        lambda lpi, test: _eval_lpi(lpi, test, cfg),
        ticks, train_len=4000, test_len=2000, step=2000)
    pooled_trades = []
    pooled_probs, pooled_labels = [], []
    for fold in wf["folds"]:
        pooled_trades.extend(fold.get("trades", []))
    pooled_probs = list(wf.get("probs", []))
    pooled_labels = list(wf.get("labels", []))
    pooled_metrics = compute_metrics(
        pooled_trades, None, cfg.initial_capital,
        probs=pooled_probs, labels=pooled_labels,
        n_opportunities=len(pooled_probs))
    wf["aggregate"] = pooled_metrics
    # drop the per-fold trade lists from the persisted report (the pooled
    # list + per-fold metrics carry the evidence; the raw folds would
    # bloat the JSON with hundreds of trade dicts)
    for fold in wf["folds"]:
        fold.pop("trades", None)
    wf.pop("probs", None)
    wf.pop("labels", None)

    # --- out-of-sample (split defined BEFORE the run) ---
    split = define_oos_split(len(ticks), oos_frac=0.2)
    oos = run_oos(_fit_lpi, lambda lpi, test: _eval_lpi(lpi, test, cfg),
                  ticks, split)

    # --- Monte Carlo over the pooled walk-forward trades ---
    mc = monte_carlo([t["pnl"] for t in pooled_trades], n_sims=1000,
                     seed=0, initial_capital=cfg.initial_capital,
                     mode="reshuffle") if pooled_trades else {}

    # --- regime split ---
    regime_split = metrics_by_regime(pooled_trades, regime_by_ts)

    # --- ablation re-tests (Stage 2 + Stage 3 harnesses) ---
    abl_n = 3000 if quick else 5000
    abl = ablate_features(n=abl_n)
    perps_n = 5000 if quick else 8000
    perps_abl = ablate_perps(n=perps_n)
    forced = validate_forced_flow(n=5000 if quick else 8000)
    forced_rows = []
    for row in forced:
        prior = row["prior"]["test"]
        forced_rows.append({
            "scenario": row["scenario"],
            "forced_skill_down": round(row["forced"]["skill_down"], 4),
            "forced_confidence": row["forced"]["confidence"],
            "forced_tradeable_alone": row["forced"]["tradeable_alone"],
            "prior_skill_cal": (round(prior["skill_cal"], 4)
                                if prior else None),
            "verdict": ("reject: standalone trigger"
                        if not row["forced"]["tradeable_alone"]
                        else "keep: standalone trigger")})

    # --- collinearity-capable learner benchmark (perps pairs) ---
    pair_n = 3000 if quick else 5000
    train_pairs = labeled_feature_pairs(TRAIN_SEED, pair_n, use_perps=True)
    test_pairs = labeled_feature_pairs(TEST_SEED, pair_n, use_perps=True)
    collinear = benchmark_learners(train_pairs, test_pairs)

    # --- sensitivity: learning-rate sweep ---
    lr_values = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05] if not quick \
        else [0.002, 0.005, 0.02]
    sens = sensitivity_sweep("lpi_lr", lr_values,
                             lambda lr: _lr_skill(lr, n=pair_n),
                             metric_key="skill")
    sens["cliffs"] = detect_cliffs(sens, "skill")

    # --- shadow head: SafeUpdater offsets vs the live calibration ---
    shadow = ShadowCalibration(offset=0.0)
    updater = SafeUpdater()
    lpi = _fit_lpi(list(synthetic(TRAIN_SEED, pair_n)))
    lpi.learn = False
    lpi.pending.clear()
    lpi.resolved.clear()
    for t in synthetic(TEST_SEED, pair_n):
        lpi.step(t)
    for raw_p, cal_p, y in lpi.resolved:
        updater.apply_outcome("very_short", cal_p, int(y), resolved=True)
    offset = updater.offsets.get("very_short", 0.0)
    shadow = ShadowCalibration(offset=offset)
    for _, cal_p, y in lpi.resolved:
        shadow.observe(cal_p, int(y))
    shadow_rec = shadow.recommendation()
    shadow_rec["offset"] = round(offset, 4)
    # The recommendation above is a MEASURED win — on SYNTHETIC labels.
    # Stage 9 §15.7: offsets are promoted only after OOS validation on
    # REAL data. A synthetic win is reported, never applied: the live
    # head is untouched by this runner.
    if shadow_rec["promoted"]:
        shadow_rec["promoted"] = False
        shadow_rec["reason"] += (" — measured win on SYNTHETIC labels only; "
                                 "NOT promoted in production (real-data OOS "
                                 "confirmation required, Stage 9 §15.7)")

    # --- trust-gate re-tune (recordings first, synthetic procedure second) ---
    raw_dir = Path(__file__).resolve().parent / "state" / "predator" / "raw"
    retune = retune_trust_gate(recordings_dir=str(raw_dir))
    retune_synth = retune_trust_gate(ticks=list(synthetic(TRAIN_SEED, 8000)))
    retune["synthetic_procedure_run"] = retune_synth

    # --- leakage / lookahead / universe guard proofs ---
    guards = {}
    # (a) causal feature passes, leaky feature is caught
    def causal_mean(ts_list):
        return [sum(t.mid for t in ts_list[:i + 1]) / (i + 1)
                for i in range(len(ts_list))]

    def leaky_mean(ts_list):
        # uses the NEXT tick's mid — a deliberate future leak
        return [(ts_list[i + 1].mid if i + 1 < len(ts_list) else ts_list[i].mid)
                for i in range(len(ts_list))]

    sample = list(synthetic(7, 50))
    try:
        assert_feature_causal(causal_mean, sample, 20)
        guards["causal_feature_passes"] = True
    except LeakageError as e:  # noqa: BLE001 — the guard must NOT fire here
        guards["causal_feature_passes"] = False
        guards["causal_feature_error"] = str(e)
    try:
        assert_feature_causal(leaky_mean, sample, 20)
        guards["leaky_feature_caught"] = False
    except LeakageError:
        guards["leaky_feature_caught"] = True
    try:
        check_provenance([FeatureProvenance("flow", ts=10, max_input_ts=12)])
        guards["provenance_guard_caught"] = False
    except LeakageError:
        guards["provenance_guard_caught"] = True
    # (b) lookahead fill is caught; a same-tick fill passes
    future_tick = ticks[100]
    try:
        validate_fill({"order_ts": 10, "fill_ts": 10,
                       "price": future_tick.mid * 1.05},
                      {10: ticks[10]})
        guards["lookahead_fill_caught"] = False
    except LookaheadError:
        guards["lookahead_fill_caught"] = True
    try:
        validate_fill({"order_ts": 10, "fill_ts": 11,
                       "price": ticks[11].mid}, ticks_by_ts)
        guards["honest_fill_passes"] = True
    except LookaheadError as e:  # noqa: BLE001 — must NOT fire here
        guards["honest_fill_passes"] = False
        guards["honest_fill_error"] = str(e)
    # (c) universe fixed before the run; a new symbol is refused
    uni = ReplayUniverse()
    for s in UNIVERSE:
        uni.check(s)
    try:
        uni.check("DOGEUSDT")
        guards["universe_fixed"] = False
    except Exception:  # noqa: BLE001 — UniverseError expected
        guards["universe_fixed"] = True
    guards["universe"] = list(uni.symbols)

    report = BacktestReport(
        provenance="synthetic",
        config={"initial_capital": cfg.initial_capital,
                "taker_fee": cfg.taker_fee, "maker_fee": cfg.maker_fee,
                "impact_kappa_bps": cfg.impact_kappa_bps,
                "round_trip_cost_bps_at_zero_spread":
                    costs.round_trip_cost_bps(),
                "n_ticks": n, "train_seed": TRAIN_SEED,
                "test_seed": TEST_SEED, "universe": list(UNIVERSE)},
        metrics=pooled_metrics,
        walk_forward=wf,
        monte_carlo=mc,
        ablation={"stage2_features": abl, "stage3_perps": perps_abl,
                  "forced_flow_perps_prior": forced_rows,
                  "collinear_learner": collinear,
                  "rows": abl["rows"]},
        sensitivity=sens,
        regime_split=regime_split,
        shadow_head=shadow_rec,
        retune=retune,
        leakage_guards=guards,
        notes=[
            "SYNTHETIC data throughout (deterministic generator, planted "
            "flow->price edge). Numbers prove the plumbing learns and the "
            "framework measures; nothing here is a claim about real markets.",
            f"OOS split: {split.to_dict()} (defined before the run).",
            f"OOS metrics: {oos['metrics']}",
            "No zero-cost backtest: every trade carries two-leg taker "
            "fees + slippage vs the fill-tick mid (see _enrich_trades).",
            "90% win-rate objective: investigated, not forced — the "
            "pooled win rate is reported next to expectancy and max "
            "drawdown in the headline; a high win rate with catastrophic "
            "losses would fail the report, not pass it.",
        ])
    report.notes.append(f"runner wall time: {time.time() - t0:.1f} s")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--out", default="stage10_report.json")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--retune-only", action="store_true")
    args = ap.parse_args(argv)
    if args.retune_only:
        raw_dir = Path(__file__).resolve().parent / "state" / "predator" / "raw"
        rep = retune_trust_gate(recordings_dir=str(raw_dir))
        print(f"trust-gate re-tune: verdict {rep['verdict']} "
              f"({rep['reason']})")
        for head, hv in (rep.get("heads") or {}).items():
            print(f"  {head}: skill {hv.get('skill')} n_eff {hv.get('n_eff')} "
                  f"t {hv.get('t_stat')} trusted {hv.get('trusted')}")
            print(f"    -> {hv.get('recommendation')}")
        print(f"live-run command (to produce real recordings): "
              f"{rep['live_run_command']}")
        return 0
    report = run_full(n=args.n, quick=args.quick)
    report.save_json(args.out)
    print(report.render_text())
    print(f"\nreport saved: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
