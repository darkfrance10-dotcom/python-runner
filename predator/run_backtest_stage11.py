"""Stage 11 validation runner (Part 13) — SYNTHETIC unless stated otherwise.

Validates the prop-firm adapter (``core/propfirm.py``) against the
Stage 10 backtesting framework, and proves the Stage 11 SafeUpdater
cumulative-offset bound:

1. Re-runs the Stage 10 pooled walk-forward (same generator, same
   seeds, train 4000 / test 2000 / step 2000, n=12000) and replays
   its trades + chained equity curves through the EXAMPLE rule set
   (``config/propfirm_example.yaml`` — EXAMPLE values, not any real
   firm's rules) via ``core.propfirm.validate_challenge``. Reports:
   (a) whether the challenge would have passed/failed on the
   synthetic data, (b) which rule bound first, (c) the cost of the
   rules in foregone profit (admitted vs unfiltered metrics on the
   same data).
2. SafeUpdater bound proof: 5000 same-direction matured outcomes
   (the Stage 10 failure mode — the shadow head walked to -4.7491)
   through the bounded updater; reports the final offset and the
   maximum |offset| reached, both of which must stay within the cap.
3. Baseline sanity: the same replay with every rule disabled admits
   every trade (foregone profit 0) — the adapter adds vetoes, it
   never invents trades.

Usage (from ``predator/``):
    python run_backtest_stage11.py [--n 12000] [--out stage11_report.json]
    python run_backtest_stage11.py --quick   (n=8000, ~half the time)

PAPER only; no network; deterministic given the seeds below.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.backtesting import run_walk_forward
from core.config import Config
from core.loss_analysis import SafeUpdater
from core.propfirm import (PropFirmRules, load_rules, validate_challenge)
from core.replay import synthetic
from run_backtest_stage10 import _enrich_trades, _eval_lpi, _fit_lpi

TRAIN_SEED = 1


def run_validation(n=12000, quick=False):
    cfg = Config()
    t0 = time.time()
    if quick:
        n = min(n, 8000)
    ticks = list(synthetic(TRAIN_SEED, n))
    # run_walk_forward keeps per-fold trades but not per-fold equity
    # curves, so the eval closure captures (test ticks, curve, trades).
    captured: list = []

    def _eval_capture(lpi, test):
        res = _eval_lpi(lpi, test, cfg)
        captured.append((list(test), res["equity_curve"], res["trades"]))
        return res

    wf = run_walk_forward(_fit_lpi, _eval_capture,
                          ticks, train_len=4000, test_len=2000, step=2000)
    # Chain the per-fold test segments into one continuous run: the
    # folds' equity curves each start at initial capital, so each
    # fold's curve is offset by (running equity - initial) at its
    # start. Test windows are disjoint and increasing in ts, so the
    # chained curve is chronological.
    trades, curve = [], []
    running_eq = cfg.initial_capital
    fold_summaries = []
    for i, (test_ticks, fold_curve, fold_trades) in enumerate(captured):
        offset = running_eq - cfg.initial_capital
        for t, eq in zip(test_ticks, fold_curve):
            curve.append((float(t.ts), float(eq) + offset))
        if fold_curve:
            running_eq = float(fold_curve[-1]) + offset
        trades.extend(fold_trades)
        fm = wf["folds"][i]["metrics"]
        fold_summaries.append({
            "fold": i, "test": wf["folds"][i]["test"],
            "n_trades": fm.get("n_trades"),
            "net_pnl": fm.get("net_pnl"),
            "win_rate": fm.get("win_rate"),
            "max_drawdown": fm.get("max_drawdown")})
    # Drop the per-fold trade lists from the report (the chained curve
    # + per-fold metrics carry the evidence).
    for fold in wf["folds"]:
        fold.pop("trades", None)

    rules = load_rules(Path(__file__).resolve().parent
                       / "config" / "propfirm_example.yaml")
    result = validate_challenge(trades, curve, rules=rules,
                                initial_capital=cfg.initial_capital,
                                data_provenance="synthetic")
    # Second variant — sizing-compatible: the backtest sizes through
    # SURVIVOR's Stage 2 ``size()`` (leverage cap only, no exposure
    # caps), so its trades carry ~2x-equity notional and the example
    # per-symbol 100% cap blocks every one of them. That IS the
    # example-template result (reported first, unedited). To exercise
    # the REMAINING rules (drawdowns, target, min days, consistency)
    # the same replay is run once more with the position limits and
    # leverage loosened to the backtest's sizing envelope (3x) — a
    # measurement device, not a different claim: it shows which of
    # the other rules would bind if the sizing were made compatible.
    compatible = PropFirmRules(
        daily_dd_limit=rules.daily_dd_limit,
        daily_dd_trailing=rules.daily_dd_trailing,
        overall_dd_limit=rules.overall_dd_limit,
        overall_dd_trailing=rules.overall_dd_trailing,
        profit_target=rules.profit_target,
        max_leverage=3.0, max_symbol_notional=3.0, max_total_notional=3.0,
        max_open_positions=rules.max_open_positions,
        min_trading_days=rules.min_trading_days,
        news_window_s=rules.news_window_s,
        news_impacts=rules.news_impacts,
        friday_close_hour=rules.friday_close_hour,
        monday_open_hour=rules.monday_open_hour,
        flat_before_weekend=rules.flat_before_weekend,
        max_day_share=rules.max_day_share)
    result_compatible = validate_challenge(
        trades, curve, rules=compatible,
        initial_capital=cfg.initial_capital, data_provenance="synthetic")
    # Baseline sanity: every rule disabled admits everything.
    disabled = PropFirmRules.from_dict({"enabled": False})
    baseline = validate_challenge(trades, curve, rules=disabled,
                                  initial_capital=cfg.initial_capital,
                                  data_provenance="synthetic")
    assert baseline["n_trades_blocked"] == 0, \
        "disabled adapter blocked trades — the adapter must be pass-through"
    assert baseline["foregone_pnl"] == 0.0

    # SafeUpdater bound proof (Stage 10 failure mode): 5000
    # same-direction matured outcomes. Unbounded, the offset would
    # walk to -50.0 (5000 x -0.01); with the cap it must stop at -0.5.
    updater = SafeUpdater()
    max_abs = 0.0
    for i in range(5000):
        rec = updater.apply_outcome("very_short", 0.9, 0, resolved=True,
                                    ts=float(i))
        max_abs = max(max_abs, abs(rec["offset"]))
    bound = {
        "n_outcomes": 5000, "direction": "all losses at stated p=0.9",
        "cap": updater.max_cumulative_offset,
        "final_offset": round(updater.offsets["very_short"], 4),
        "max_abs_offset": round(max_abs, 4),
        "within_cap": max_abs <= updater.max_cumulative_offset + 1e-12,
        "n_capped_events": sum(1 for e in updater.events if e.get("capped")),
        "unbounded_would_be": -50.0,
    }
    assert bound["within_cap"], "SafeUpdater bound violated in validation"

    report = {
        "provenance": "synthetic",
        "config": {"n_ticks": n, "train_seed": TRAIN_SEED,
                   "initial_capital": cfg.initial_capital,
                   "rules_source": "config/propfirm_example.yaml (EXAMPLE values, "
                                   "not any real firm's rules)"},
        "walk_forward_folds": fold_summaries,
        "validation": result,
        "validation_sizing_compatible": result_compatible,
        "baseline_disabled_rules": {
            "n_trades_blocked": baseline["n_trades_blocked"],
            "foregone_pnl": baseline["foregone_pnl"],
            "net_pnl_admitted": baseline["net_pnl_admitted"]},
        "safe_updater_bound": bound,
        "notes": [
            "SYNTHETIC data throughout (deterministic generator, planted "
            "flow->price edge; same walk-forward as Stage 10). Nothing "
            "here is a claim about any real prop firm or real markets.",
            "The example rule values are EXAMPLES (see "
            "config/propfirm_example.yaml). A real challenge needs the "
            "firm's current official rules loaded as config.",
            "The synthetic run spans a single event-time day "
            "(12000 ticks < 86400 s at 1 tick = 1 s), so the minimum-"
            "trading-days rule cannot be met on this data — that is a "
            "property of the synthetic run's length, not of the rule. "
            "The same one-day span makes the consistency rule bind "
            "trivially (all profit falls on one day) in the "
            "sizing-compatible variant.",
            "Foregone profit = sum of the PnL of trades the rules "
            "blocked (what the unfiltered run made on them), measured "
            "on the same data — the cost of the rules, not a forecast.",
            f"runner wall time: {time.time() - t0:.1f} s",
        ],
    }
    return report


def render_text(report: dict) -> str:
    v = report["validation"]
    ch = v["challenge"]
    vc = report["validation_sizing_compatible"]
    chc = vc["challenge"]
    b = report["safe_updater_bound"]
    lines = [
        "STAGE 11 PROP-FIRM VALIDATION — provenance: synthetic",
        f"rules: {report['config']['rules_source']}",
        "",
        "== challenge verdict (example rules, synthetic data) ==",
        f"verdict: {ch['verdict']}  binding rule: {v['binding_rule']} "
        f"(first at ts={v['first_binding_ts']})",
        f"failures: {ch['failures']}",
        f"profit target reached: {ch['profit_target_reached']}  "
        f"trading days: {ch['trading_days']} (min {ch['min_trading_days']})  "
        f"news: {ch['news_evaluation']}",
        f"consistency: {ch['consistency']}",
        f"breaches: {ch['breaches']}",
        "",
        "== cost of the rules (same data, with vs without) ==",
        f"trades: {v['n_trades_unfiltered']} unfiltered -> "
        f"{v['n_trades_admitted']} admitted ({v['n_trades_blocked']} blocked)",
        f"net PnL: {v['net_pnl_unfiltered']} unfiltered -> "
        f"{v['net_pnl_admitted']} admitted  "
        f"foregone: {v['foregone_pnl']}",
        f"win rate: {v['metrics_unfiltered']['win_rate']} -> "
        f"{v['metrics_admitted']['win_rate']}  "
        f"profit factor: {v['metrics_unfiltered']['profit_factor']} -> "
        f"{v['metrics_admitted']['profit_factor']}  "
        f"max drawdown: {v['metrics_unfiltered']['max_drawdown']} -> "
        f"{v['metrics_admitted']['max_drawdown']}",
        f"filtered equity final: {v['filtered_equity_final']} "
        f"(unfiltered {v['unfiltered_equity_final']})",
        "",
        "== sizing-compatible variant (position limits / leverage at 3x, "
        "other rules unchanged) ==",
        f"verdict: {chc['verdict']}  binding rule: {vc['binding_rule']} "
        f"(first at ts={vc['first_binding_ts']})",
        f"failures: {chc['failures']}",
        f"profit target reached: {chc['profit_target_reached']}  "
        f"trading days: {chc['trading_days']}  "
        f"consistency: {chc['consistency']}",
        f"breaches: {chc['breaches']}",
        f"trades: {vc['n_trades_unfiltered']} -> {vc['n_trades_admitted']} "
        f"admitted ({vc['n_trades_blocked']} blocked)",
        f"net PnL: {vc['net_pnl_unfiltered']} -> {vc['net_pnl_admitted']}  "
        f"foregone: {vc['foregone_pnl']}",
        f"win rate: {vc['metrics_unfiltered']['win_rate']} -> "
        f"{vc['metrics_admitted']['win_rate']}  "
        f"profit factor: {vc['metrics_unfiltered']['profit_factor']} -> "
        f"{vc['metrics_admitted']['profit_factor']}  "
        f"max drawdown: {vc['metrics_unfiltered']['max_drawdown']} -> "
        f"{vc['metrics_admitted']['max_drawdown']}",
        f"filtered equity final: {vc['filtered_equity_final']} "
        f"(unfiltered {vc['unfiltered_equity_final']})",
        "",
        "== SafeUpdater cumulative-offset bound (Stage 10 follow-up) ==",
        f"{b['n_outcomes']} same-direction outcomes: final offset "
        f"{b['final_offset']} (cap ±{b['cap']}), max |offset| "
        f"{b['max_abs_offset']}, within cap: {b['within_cap']}, "
        f"capped events: {b['n_capped_events']} "
        f"(unbounded would have been {b['unbounded_would_be']})",
        "",
        "== walk-forward folds (Stage 10, re-run) ==",
    ]
    for f in report["walk_forward_folds"]:
        lines.append(f"  fold {f['fold']}: test {f['test']} trades "
                     f"{f['n_trades']} win {f['win_rate']} "
                     f"net {f['net_pnl']} MDD {f['max_drawdown']}")
    lines.append(f"baseline (rules disabled): blocked "
                 f"{report['baseline_disabled_rules']['n_trades_blocked']}, "
                 f"foregone {report['baseline_disabled_rules']['foregone_pnl']}")
    for note in report["notes"]:
        lines.append(f"NOTE: {note}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--out", default="stage11_report.json")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    report = run_validation(n=args.n, quick=args.quick)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(render_text(report))
    print(f"\nreport saved: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
