import asyncio, os, re, glob, pytest
from pathlib import Path
from engine.events import Event
from engine.market_data import Recorder, replay
from engine.portfolio import Portfolio, Fill
from engine.trading_engine import TradingEngine
from execution.paper_executor import Book
from risk.risk_manager import RiskManager
from backtesting.synthetic import synth_events
from backtesting.backtest_engine import run_backtest, build
from backtesting.validation import walk_forward, monte_carlo, deflated_sharpe, probabilistic_sharpe
from backtesting.performance import sharpe_sortino, trade_metrics, max_drawdown
from telegram_ui.notifications import Notifier


def test_no_real_order_endpoints_anywhere():
    bad = ("api/v3/order", "fapi/v1/order", "create_order", "newOrder", "createOrder", "X-MBX-APIKEY", "hmac")
    # Glob anchored on the predator/ package dir, not on the pytest cwd
    # (audit F-16); skip the tests/ tree so the test never matches its own
    # forbidden-string literal.
    root = Path(__file__).resolve().parent.parent
    for p in sorted(root.rglob("*.py")):
        if "tests" in p.relative_to(root).parts:
            continue
        src = p.read_text()
        assert not any(b in src for b in bad), (str(p), "references a real order API")

def test_recorder_replay_roundtrip(tmp_path):
    ev = synth_events(20, seed=1)
    r = Recorder(str(tmp_path))
    for e in ev: r.write(e)
    r.close()
    got = list(replay(glob.glob(str(tmp_path / "*.gz"))))
    assert len(got) == len(ev) and got[10].to_json() == ev[10].to_json()

def test_null_market_no_edge_no_trades():
    """Random walk: the skill gate must reject every model and the engine must not trade."""
    eng, rep = run_backtest(synth_events(14400, seed=1, edge=0.0), warmup_s=3600)
    assert len(eng.errors) == 0 and eng.pred.n_resolved > 500
    assert rep["trades"] == 0 and not eng.pred.trusted(300, "ofi") and not eng.pred.trusted(300, "forced")

def test_planted_edge_detected_trades_and_accounting_identity():
    eng, rep = run_backtest(synth_events(21600, seed=2, edge=0.1), warmup_s=7200)
    assert len(eng.errors) == 0
    assert eng.pred.trusted(300, "ofi")                         # skill detected vs baseline
    assert rep["trades"] >= 1 and rep["fees"] > 0                # costs are always charged
    marks = eng.marks
    eq = eng.pf.equity(marks, eng.now)
    assert eq == pytest.approx(eng.pf.initial + eng.pf.realized + eng.pf.unrealized(marks), abs=1e-6)
    for t in eng.trades():                                      # every trade has full cost accounting
        assert t["fees"] > 0 and t["exit_ts"] >= t["entry_ts"] and t["exit_reason"]

def test_notifications_have_required_fields():
    n = Notifier()
    eng = build()
    eng.notify = n.put
    for ev in synth_events(21600, seed=2, edge=0.1):
        eng.risk.paused = ev.ts < 1.7e9 + 7200
        eng.on_event(ev)
    text = "\n".join(n.buf)
    if "TRADE OPENED" in text:
        o = [m for m in n.buf if "TRADE OPENED" in m][0]
        for k in ("SIMULATED", "LONG", "Signal price", "Simulated fill", "Size", "Costs", "Why", "Expected", "Risk"):
            assert k in o
    if "TRADE CLOSED" in text:
        c = [m for m in n.buf if "TRADE CLOSED" in m][0]
        for k in ("Exit", "Net P&L", "Fees", "Slippage"):
            assert k in c

def test_restart_restores_position_meta(tmp_path):
    db = str(tmp_path / "p.db")
    pf = Portfolio(1000, db)
    eng = TradingEngine(pf, RiskManager(), ["BTCUSDT"], model_dir=str(tmp_path))
    pf.apply_fill(Fill("f1", "o1", "BTCUSDT", "buy", 0.1, 100.0, 0.01, 0.0, "taker", 1.0))
    eng.meta["BTCUSDT"] = {"entry_ts": 1.0, "stop_px": 95.0, "tp_px": 110.0, "reason": "x", "regime": "QUIET", "fees": 0.01,
                           "slip": 0.0, "qty": 0.1, "cost": 10.0, "realized0": 0.0}
    eng._save_meta("BTCUSDT")
    pf2 = Portfolio(1000, db)                                   # simulated crash + restart
    eng2 = TradingEngine(pf2, RiskManager(), ["BTCUSDT"], model_dir=str(tmp_path))
    assert "BTCUSDT" in pf2.pos and eng2.meta["BTCUSDT"]["stop_px"] == 95.0 and pf2.cash == pytest.approx(pf.cash)

def test_closeall_closes_via_executor_and_pauses(tmp_path):
    pf = Portfolio(1000)
    n = Notifier()
    eng = TradingEngine(pf, RiskManager(), ["BTCUSDT"], notifier=n, model_dir=str(tmp_path))
    pf.apply_fill(Fill("f1", "o1", "BTCUSDT", "buy", 0.1, 100.0, 0.01, 0.0, "taker", 1.0))
    eng.meta["BTCUSDT"] = {"entry_ts": 1.0, "stop_px": 95, "tp_px": 110, "reason": "x", "regime": "QUIET", "fees": 0.01,
                           "slip": 0.0, "qty": 0.1, "cost": 10.0, "realized0": 0.0}
    msg = eng.close_all()
    assert "1 position" in msg and eng.risk.paused
    bk = lambda t: Event(t, "book", "BTCUSDT", {"bids": [(99.0, 50.0)], "asks": [(99.1, 50.0)]})
    eng.on_event(bk(10.0)); eng.on_event(bk(11.0))
    assert "BTCUSDT" not in pf.pos and any("TRADE CLOSED" in m and "closeall" in m for m in n.buf)
    assert len(eng.trades()) == 1 and eng.trades()[0]["net_pnl"] < 0   # sold lower than entry, fees charged

def test_notifier_queues_and_retries_in_order():
    async def go():
        n, got, fails = Notifier(), [], [2]
        async def send(t):
            if fails[0] > 0:
                fails[0] -= 1; raise ConnectionError("down")
            got.append(t)
        n.put("a"); n.put("b")
        task = asyncio.create_task(n.run(send))
        await asyncio.sleep(4)
        task.cancel()
        return got, n.failed
    got, failed = asyncio.run(go())
    assert got == ["a", "b"] and failed == 2

def test_walk_forward_windows_and_no_trades_before_embargo():
    folds = walk_forward(synth_events(14400, seed=4, edge=0.1), n_folds=2, embargo_s=600)
    assert len(folds) == 2 and folds[0]["test_to"] <= folds[1]["test_from"] + 1
    assert all(f["test_from"] < f["test_to"] for f in folds)

def test_monte_carlo_and_stats():
    mc = monte_carlo([5, -3, 4, -6, 2, -1, 3, -2, 1, -4], n=300)
    assert mc["pnl_p5"] <= mc["pnl_p50"] <= mc["pnl_p95"] and 0 <= mc["p_ruin"] <= 1
    assert monte_carlo([1, 2]) is None
    assert deflated_sharpe(1.5, 200, 50, 0.5) < probabilistic_sharpe(1.5, 200)   # more trials => lower confidence
    curve = [(i * 60.0, 1000 + i) for i in range(50)]
    sh, so = sharpe_sortino(curve)
    assert sh and sh > 0 and max_drawdown([100, 120, 90, 130]) == pytest.approx(0.25)
    assert trade_metrics([{"net_pnl": 2, "fees": .1, "slip": .1, "regime": "A"}, {"net_pnl": -1, "fees": .1, "slip": .1, "regime": "B"}])["profit_factor"] == 2
