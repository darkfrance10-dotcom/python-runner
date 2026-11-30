import hashlib, json
from predator.config import Config
from predator.data.synthetic import SyntheticMarket
from predator.data.recorder import Recorder, replay
from predator.engine import PredatorEngine
from predator.backtest import validation as V
from predator.backtest.runner import run_events, report
from predator.backtest.metrics import trade_metrics, calibration_report

CFG = Config(symbols=("BTCUSDT",), venues=("binance",), audit_path="")


def events(sec=900, **kw): return list(SyntheticMarket(duration_s=sec, seed=3, **kw).events())


def digest(eng):
    return hashlib.sha256(json.dumps([eng.equity_curve[-5:], eng.trade_log, eng.hunter.counts, eng.n_events], sort_keys=True, default=str).encode()).hexdigest()


def test_deterministic_replay_and_recorded_replay_equal(tmp_path):
    evs = events(600)
    a = PredatorEngine(CFG, survivor_audit_path=""); [a.on_event(e) for e in evs]
    p = str(tmp_path / "r.jsonl.gz"); r = Recorder(p); [r.write(e) for e in evs]; r.close()
    b = PredatorEngine(CFG, survivor_audit_path=""); [b.on_event(e) for e in replay(p)]
    assert digest(a) == digest(b) and a.n_events == len(evs)


def test_no_edge_means_no_trading_and_capital_untouched():
    e = PredatorEngine(CFG, survivor_audit_path="")
    for ev in events(1500, edge=0.0): e.on_event(ev)
    assert e.sim.equity == 1000.0 and not e.trade_log and e.hunter.counts["EXECUTABLE"] == 0
    assert all(a.failures == 0 for a in e.agents.values())


def test_features_have_no_lookahead():
    ok, n, bad = V.truncation_invariance(CFG, events(400), probe_every=1000)
    assert ok, bad and n >= 3


def test_stale_book_blocks_trading_and_survivor_vetoes():
    e = PredatorEngine(CFG, survivor_audit_path=""); evs = events(300)
    for ev in evs: e.on_event(ev)
    e.advance(evs[-1]["ts"] + 60)                      # feed silently died for 60 s
    assert e.quality.is_stale(("binance", "BTCUSDT"), e.last_ts) and e.health(e.last_ts)["BTCUSDT"] == 0.0


def test_gap_event_invalidates_book():
    e = PredatorEngine(CFG, survivor_audit_path=""); evs = events(200)
    for ev in evs: e.on_event(ev)
    e.on_event({"kind": "gap", "venue": "binance", "symbol": "BTCUSDT", "ts": evs[-1]["ts"], "reason": "desync: test"})
    assert e.book_ok["BTCUSDT"] is False and e.quality.stats[("binance", "BTCUSDT")]["resyncs"] >= 1


def test_survivor_halt_flattens_and_blocks(tmp_path):
    cfg = CFG.with_(max_drawdown=0.01)
    e = PredatorEngine(cfg, survivor_audit_path=str(tmp_path / "a.jsonl")); evs = events(200)
    for ev in evs[:200]: e.on_event(ev)
    e.sim.cash -= 20.0                                 # force a 2% equity loss
    e._survivor_tick(e.last_ts + 5); assert e.survivor.state == "HALTED" and not e.trading_enabled(e.last_ts)


def test_backtest_segments_disable_trading_in_train_and_report_per_segment():
    evs = events(900, edge=0.5); t0 = evs[0]["ts"]
    segs = [(t0, t0 + 450, "train"), (t0 + 450, t0 + 700, "validation"), (t0 + 700, t0 + 901, "oos")]
    eng = run_events(CFG, iter(evs), segs); r = report(eng, segs)
    assert r["segments"]["train"]["trades"] == 0 and set(r["segments"]) == {"train", "validation", "oos"}
    assert all(r["segments"][k]["segment"] == k for k in r["segments"])


def test_metrics_math():
    tr = [{"net": 2.0, "gross": 2.5, "fees": .5, "slippage": 0, "funding": 0, "opened_ts": 0, "closed_ts": 10, "symbol": "A", "regime": "X", "reason": "TARGET"},
          {"net": -1.0, "gross": -.5, "fees": .5, "slippage": 0, "funding": 0, "opened_ts": 20, "closed_ts": 30, "symbol": "A", "regime": "X", "reason": "STOP"},
          {"net": 3.0, "gross": 3.5, "fees": .5, "slippage": 0, "funding": 0, "opened_ts": 40, "closed_ts": 50, "symbol": "B", "regime": "Y", "reason": "TARGET"}]
    m = trade_metrics(tr, None, 1000.0)
    assert m["win_rate"] == 2 / 3 and m["profit_factor"] == 5.0 and abs(m["expectancy"] - 4 / 3) < 1e-9 and m["per_symbol"]["B"]["net"] == 3.0
    c = calibration_report([([0.8, 0.1, 0.1], 0), ([0.1, 0.8, 0.1], 1), ([0.7, 0.2, 0.1], 1)]); assert c["n"] == 3 and 0 <= c["ece"] <= 1


def test_monte_carlo_and_signflip_on_zero_edge_trades():
    import numpy as np
    rng = np.random.default_rng(0); tr = [{"net": float(x)} for x in rng.normal(0, 1, 300)]
    mc = V.monte_carlo(tr); assert mc["prob_loss"] > 0.1
    assert V.sign_flip_test(tr)["p_value"] > 0.05
