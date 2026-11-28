"""Stage 10 tests: advanced backtesting (Part 12).

No real network anywhere in this file. Cwd-independent (tmp_path +
Path(__file__) only) and proxy-proof (conftest sanitizer). All market
results are SYNTHETIC (deterministic generator, planted flow->price
edge) and are labeled as such — they prove the framework measures,
nothing about real markets.
"""
import math

import pytest

from core.backtest import run as bt_run
from core.backtesting import (
    UNIVERSE, BacktestReport, CostModel, FeatureProvenance,
    LeakageError, LookaheadError, ReplayUniverse, ShadowCalibration,
    ablate_features, assert_feature_causal, check_provenance,
    compute_metrics, define_oos_split, detect_cliffs,
    flag_ood, head_ewz_reference, labeled_feature_pairs,
    metrics_by_regime, monte_carlo, ood_zscores, regime_for_ticks,
    retune_trust_gate, run_oos, run_walk_forward, sensitivity_sweep,
    validate_fill, walk_forward_windows,
)
from core.collinear_learner import benchmark_learners
from core.config import Config
from core.lpi import LPI
from core.replay import synthetic


# ---------------------------------------------------------------- metrics
def test_metrics_known_values():
    trades = [{"pnl": 10.0, "fees": 1.0, "slippage": 0.5, "qty": 1.0,
               "entry": 100.0, "notional": 100.0},
              {"pnl": -4.0, "fees": 1.0, "slippage": 0.5, "qty": 1.0,
               "entry": 100.0, "notional": 100.0},
              {"pnl": 6.0, "fees": 1.0, "slippage": 0.5, "qty": 1.0,
               "entry": 100.0, "notional": 100.0},
              {"pnl": -2.0, "fees": 1.0, "slippage": 0.5, "qty": 1.0,
               "entry": 100.0, "notional": 100.0}]
    m = compute_metrics(trades, [1000, 1010, 1006, 1012, 1010], 1000.0)
    assert m["n_trades"] == 4
    assert m["win_rate"] == 0.5
    assert m["profit_factor"] == pytest.approx(16.0 / 6.0, rel=1e-3)
    assert m["expectancy"] == pytest.approx(2.5)
    assert m["avg_win"] == pytest.approx(8.0)
    assert m["avg_loss"] == pytest.approx(-3.0)
    assert m["net_pnl"] == pytest.approx(10.0)
    assert m["fees"] == pytest.approx(4.0)
    assert m["slippage"] == pytest.approx(2.0)
    assert m["turnover"] == pytest.approx(800.0)
    assert m["max_drawdown"] == pytest.approx(4.0 / 1010.0, abs=1e-3)
    assert m["sharpe_trade"] > 0
    assert m["costs_known"] is True


def test_metrics_empty_is_zero_not_nan():
    m = compute_metrics([], [1000.0], 1000.0)
    assert m["n_trades"] == 0
    assert m["win_rate"] == 0.0
    assert m["profit_factor"] == 0.0
    assert m["max_drawdown"] == 0.0
    assert not math.isnan(m["sharpe_trade"])


def test_metrics_calibration_and_fpr():
    probs = [0.9] * 50 + [0.1] * 50
    labels = [1] * 45 + [0] * 5 + [1] * 5 + [0] * 45
    m = compute_metrics([{"pnl": 1.0}] * 10, None, 1000.0,
                        probs=probs, labels=labels)
    assert m["calibration"] is not None
    assert m["calibration"]["skill"] > 0.5  # near-perfect calibration
    # FPR at thr 0.55: FP=5 (p=0.9,y=0), TN=45 -> 5/50 = 0.1
    assert m["false_positive_rate"] == pytest.approx(0.1)


def test_cost_model_from_config_no_zero_cost():
    cfg = Config()
    costs = CostModel.from_config(cfg)
    assert costs.taker_fee == 0.0004
    assert costs.maker_fee == 0.0002
    assert costs.fee_for(6.0, 100.0) == pytest.approx(0.24)
    assert costs.round_trip_cost_bps() == pytest.approx(8.0)  # 2 x 4 bps
    assert costs.impact_bps(1.0) == pytest.approx(10.0)
    assert costs.funding_for(5.0, 100.0) == 0.0  # None rate: never invented


def test_report_renders_win_rate_next_to_drawdown():
    rep = BacktestReport(provenance="synthetic",
                         metrics=compute_metrics(
                             [{"pnl": 5.0}, {"pnl": -50.0}], None, 1000.0))
    text = rep.render_text()
    assert "win_rate: 0.5" in text
    assert "max_drawdown" in text
    assert "expectancy" in text
    d = rep.to_dict()
    assert BacktestReport.from_dict(d).metrics["win_rate"] == 0.5


def test_report_json_roundtrip(tmp_path):
    rep = BacktestReport(provenance="synthetic",
                         metrics={"n_trades": 3, "win_rate": 0.66})
    path = tmp_path / "rep.json"
    rep.save_json(str(path))
    loaded = BacktestReport.load_json(str(path))
    assert loaded.provenance == "synthetic"
    assert loaded.metrics["n_trades"] == 3


# ---------------------------------------------------------------- walk-forward + OOS
def test_walk_forward_windows_disjoint():
    folds = walk_forward_windows(10000, 4000, 2000, 2000)
    assert len(folds) == 3
    for (ts, te), (xs, xe) in folds:
        assert te == xs  # test starts exactly where train ends
        assert ts < te <= xs < xe
    # no two folds share a test tick
    tests = [(xs, xe) for _, (xs, xe) in folds]
    for a, b in zip(tests, tests[1:]):
        assert a[1] <= b[0]


def test_walk_forward_rejects_impossible_params():
    with pytest.raises(ValueError):
        walk_forward_windows(1000, 800, 500, 100)


def test_walk_forward_fit_sees_train_only():
    ticks = list(synthetic(1, 6000))
    seen = []

    def fit_fn(train):
        seen.append((min(t.ts for t in train), max(t.ts for t in train)))
        lpi = LPI(30)
        for t in train:
            lpi.step(t)
        return lpi

    def eval_fn(lpi, test):
        lpi.learn = False
        lpi.pending.clear()
        lpi.resolved.clear()
        rep = bt_run(test, Config(), lpi, details=True)
        return {"metrics": compute_metrics(
            [{"pnl": r["pnl"]} for r in rep["ledger"]]),
            "trades": [{"pnl": r["pnl"]} for r in rep["ledger"]]}

    wf = run_walk_forward(fit_fn, eval_fn, ticks, train_len=2000,
                          test_len=1000, step=1000)
    assert wf["n_folds"] == 4
    for fold, (lo, hi) in zip(wf["folds"], seen):
        assert fold["train"] == [lo, hi + 1] or fold["train"][0] == lo
        assert hi < fold["test"][0]  # fit never saw a test tick
        assert fold["metrics"]["n_trades"] >= 0
    assert wf["aggregate"]["n_trades"] == sum(
        f["n_trades"] for f in wf["folds"])


def test_oos_split_defined_before_run_and_untouched_by_fit():
    ticks = list(synthetic(1, 5000))
    split = define_oos_split(len(ticks), oos_frac=0.2)
    assert split.declared_before_run is True
    assert split.oos_start == split.train_end == 4000
    seen_max = []

    def fit_fn(train):
        seen_max.append(max(t.ts for t in train))
        return {"n_train": len(train)}

    def eval_fn(state, test):
        assert state["n_train"] == 4000
        assert min(t.ts for t in test) == 4000
        return {"metrics": {"n_trades": 0}}

    res = run_oos(fit_fn, eval_fn, ticks, split)
    assert seen_max == [3999]  # fit never saw a held-out tick
    assert res["split"]["declared_before_run"] is True
    assert res["split"]["train_end"] == 4000


# ---------------------------------------------------------------- Monte Carlo
def test_monte_carlo_distribution_sanity():
    pnls = [10.0, -4.0, 6.0, -2.0, 8.0, -3.0, 5.0, -1.0]
    mc = monte_carlo(pnls, n_sims=500, seed=0, initial_capital=1000.0)
    assert mc["net_pnl"]["p5"] <= mc["net_pnl"]["p50"] <= mc["net_pnl"]["p95"]
    assert mc["max_drawdown"]["p5"] <= mc["max_drawdown"]["p50"] \
        <= mc["max_drawdown"]["p95"]
    # reshuffle keeps the multiset: mean == original mean (up to fp error)
    assert mc["net_pnl"]["mean"] == pytest.approx(sum(pnls), rel=1e-9)
    assert mc["original"]["net_pnl"] == pytest.approx(sum(pnls))
    boot = monte_carlo(pnls, n_sims=200, seed=1, mode="bootstrap")
    assert boot["mode"] == "bootstrap"
    assert boot["net_pnl"]["p5"] <= boot["net_pnl"]["p95"]


def test_monte_carlo_needs_trades():
    with pytest.raises(ValueError):
        monte_carlo([])


# ---------------------------------------------------------------- ablation
def test_ablation_hawkes_changes_skill_expected_direction():
    # SYNTHETIC, n=5000: Stage 2 measured base +0.1185 / +hawkes +0.1334
    # at n=40000; at n=5000 the same direction must hold (measured in
    # development: base +0.050, +hawkes +0.114).
    res = ablate_features(n=5000)
    rows = {r["config"]: r for r in res["rows"]}
    assert rows["+hawkes"]["skill_cal"] > rows["base"]["skill_cal"]
    assert rows["+hawkes"]["verdict"] == "keep"
    assert rows["+cusum"]["verdict"] == "reject"  # margin < 0.01 bar
    # control: no edge invented on noise
    assert rows["base"]["control_skill_cal"] < 0.0


# ---------------------------------------------------------------- sensitivity
def test_sensitivity_surface_and_cliff_detection():
    # Constructed cliff: metric flips sign between value 2 and 3.
    def eval_fn(v):
        return {"skill": 0.10 if v < 3 else -0.05}

    sweep = sensitivity_sweep("lr", [1, 2, 3, 4], eval_fn, metric_key="skill")
    assert [pt["metric"] for pt in sweep["surface"]] == [0.10, 0.10, -0.05, -0.05]
    cliffs = sweep["cliffs"]
    assert len(cliffs) == 1
    assert cliffs[0]["kind"] == "sign_flip"
    assert cliffs[0]["between"] == [2, 3]
    # no cliff on a smooth surface
    smooth = sensitivity_sweep("lr", [1, 2, 3],
                               lambda v: {"skill": 0.10 + 0.01 * v},
                               metric_key="skill")
    assert smooth["cliffs"] == []
    assert detect_cliffs({"surface": []}) == []


# ---------------------------------------------------------------- leakage guards
def test_leakage_guards_catch_leaky_feature():
    ticks = list(synthetic(7, 50))

    def causal_mean(ts_list):
        return [sum(t.mid for t in ts_list[:i + 1]) / (i + 1)
                for i in range(len(ts_list))]

    def leaky_mean(ts_list):
        return [(ts_list[i + 1].mid if i + 1 < len(ts_list)
                 else ts_list[i].mid) for i in range(len(ts_list))]

    assert assert_feature_causal(causal_mean, ticks, 20) is True
    with pytest.raises(LeakageError):
        assert_feature_causal(leaky_mean, ticks, 20)


def test_provenance_guard_catches_future_input():
    with pytest.raises(LeakageError):
        check_provenance([FeatureProvenance("flow", ts=10, max_input_ts=12)])
    assert check_provenance(
        [FeatureProvenance("flow", ts=10, max_input_ts=10)]) is True


def test_lookahead_fill_caught_and_honest_fill_passes():
    ticks = list(synthetic(1, 200))
    by_ts = {t.ts: t for t in ticks}
    # fill priced from a FUTURE book (mid +5% at ts=100, filled at ts=10)
    with pytest.raises(LookaheadError):
        validate_fill({"order_ts": 10, "fill_ts": 10,
                       "price": ticks[100].mid * 1.05}, by_ts)
    # fill before the order exists
    with pytest.raises(LookaheadError):
        validate_fill({"order_ts": 10, "fill_ts": 9,
                       "price": ticks[9].mid}, by_ts)
    # honest fill: next tick's own book, at its mid
    assert validate_fill({"order_ts": 10, "fill_ts": 11,
                          "price": ticks[11].mid}, by_ts) is True


def test_universe_fixed_before_run():
    assert UNIVERSE == ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    uni = ReplayUniverse()
    for s in UNIVERSE:
        assert uni.check(s) is True
    with pytest.raises(Exception):
        uni.check("DOGEUSDT")  # never in the universe
    with pytest.raises(Exception):
        ReplayUniverse(("BTCUSDT", "DOGEUSDT"))
    assert uni.assert_fixed() is True


# ---------------------------------------------------------------- regime split
def test_regime_split_reporting():
    ticks = list(synthetic(1, 6000))
    rep = bt_run(ticks, Config(), details=True)
    regimes = regime_for_ticks(ticks)
    assert set(regimes) <= {"QUIET", "ACTIVE", "STRESSED", "UNKNOWN"}
    assert len(regimes) == len(ticks)
    regime_by_ts = {t.ts: r for t, r in zip(ticks, regimes)}
    trades = [{"pnl": r["pnl"], "open_ts": r["open_ts"]}
              for r in rep["ledger"]]
    split = metrics_by_regime(trades, regime_by_ts)
    assert set(split) == {"QUIET", "ACTIVE", "STRESSED", "UNKNOWN"}
    assert sum(v["n_trades"] for v in split.values()) == len(trades)
    assert len(trades) > 0
    for reg, m in split.items():
        if m["n_trades"]:
            assert "win_rate" in m and "max_drawdown" in m


# ---------------------------------------------------------------- shadow head
def test_shadow_head_no_promotion_without_win():
    # Live p=0.9, right only 30% of the time: live is badly overconfident
    # (base rate 0.3, so the Brier skill is well-defined and negative);
    # a negative offset pulls p toward 0.55 and helps a lot.
    live_pairs = [(0.9, 0)] * 70 + [(0.9, 1)] * 30
    # (a) offset 0: shadow == live -> no win -> no promotion
    sh = ShadowCalibration(offset=0.0, min_n=100)
    for p, y in live_pairs:
        sh.observe(p, y)
    rec = sh.recommendation()
    assert rec["promoted"] is False
    assert rec["live_skill"] == rec["shadow_skill"]
    # (b) offset -2 helps a lot, but n < min_n -> still no promotion
    sh2 = ShadowCalibration(offset=-2.0, min_n=200)
    for p, y in live_pairs:
        sh2.observe(p, y)
    assert sh2.recommendation()["promoted"] is False
    # (c) same offset, enough labels -> measured win -> promote
    sh3 = ShadowCalibration(offset=-2.0, min_n=100)
    for p, y in live_pairs:
        sh3.observe(p, y)
    rec3 = sh3.recommendation()
    assert rec3["promoted"] is True
    assert rec3["shadow_skill"] > rec3["live_skill"]


# ---------------------------------------------------------------- re-tune procedure
def test_retune_procedure_synthetic_no_change():
    ticks = list(synthetic(1, 8000))
    rep = retune_trust_gate(ticks=ticks)
    assert rep["verdict"] == "NO_CHANGE"
    assert "synthetic" in rep["reason"]
    assert rep["provenance"] == "synthetic"
    assert "live_run_command" in rep and "run_paper_v2.py --mode live" \
        in rep["live_run_command"]
    assert set(rep["heads"]) == {"very_short", "short", "intraday",
                                 "multi_hour"}
    for head, hv in rep["heads"].items():
        assert "skill" in hv and "n_eff" in hv and "t_stat" in hv
        assert "recommendation" in hv
    assert rep["candidate"] is None  # never a change on synthetic evidence


def test_retune_procedure_empty_recordings_dir(tmp_path):
    rep = retune_trust_gate(recordings_dir=str(tmp_path))
    assert rep["verdict"] == "NO_CHANGE"
    assert "no recordings" in rep["reason"]
    assert rep["n_recordings"] == 0
    assert "run_paper_v2.py --mode live" in rep["live_run_command"]


# ---------------------------------------------------------------- collinear learner
def test_collinear_benchmark_runs_and_reports_verdict():
    train_pairs = labeled_feature_pairs(1, 3000, use_perps=True)
    test_pairs = labeled_feature_pairs(2, 3000, use_perps=True)
    assert len(train_pairs[0][0]) == 9  # 5 base + 4 perps features
    res = benchmark_learners(train_pairs, test_pairs)
    assert set(res) >= {"baseline", "ridge", "whitened", "margins",
                        "verdict", "best"}
    for name in ("baseline", "ridge", "whitened"):
        assert res[name] is not None
        assert "skill" in res[name]
    assert res["verdict"].startswith(("keep:", "reject:"))


# ---------------------------------------------------------------- OOD wiring
def test_ood_wiring_from_head_stats():
    lpi = LPI(30)
    for t in synthetic(1, 2000):
        lpi.step(t)
    ref = head_ewz_reference(lpi)
    assert set(ref) == {"flow", "ret"}
    assert all(isinstance(v, tuple) and len(v) == 2 for v in ref.values())
    # an entry at the reference mean is not OOD; a 4-sigma entry is
    z = ood_zscores({"flow": ref["flow"][0], "ret": ref["ret"][0]}, ref)
    assert flag_ood(z)["ood"] is False
    z2 = ood_zscores({"flow": ref["flow"][0] + 4 * ref["flow"][1],
                      "ret": ref["ret"][0]}, ref)
    assert flag_ood(z2)["ood"] is True
    assert "flow" in flag_ood(z2)["flagged"]
