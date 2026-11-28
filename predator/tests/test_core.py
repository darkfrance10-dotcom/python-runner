import os, subprocess, re, pytest
from pathlib import Path
from config import load_config, LiveTradingForbidden
from engine.portfolio import Portfolio
from execution.paper_executor import PaperExecutor, Order, Book
from risk.risk_manager import RiskManager, RiskLimits
from telegram_ui.authentication import Authenticator, Confirmations
from telegram_ui.dashboard import render_dashboard
from telegram_ui.bot import PredatorBot

def book(ts, bid=100.0, ask=100.1, depth=10.0):
    return Book("BTC", ts, [(bid, depth), (bid - .1, depth)], [(ask, depth), (ask + .1, depth)])

def test_live_mode_refused():
    with pytest.raises(LiveTradingForbidden): load_config({"TRADING_MODE": "LIVE"})
    with pytest.raises(LiveTradingForbidden): load_config({"LIVE_TRADING_ENABLED": "true"})
    assert "SECRET" not in repr(load_config({"TELEGRAM_BOT_TOKEN": "SECRET"}))

def test_no_network_or_exchange_code_in_execution():
    # Path anchored on this file, not on the pytest cwd (audit F-16).
    src = (Path(__file__).resolve().parent.parent / "execution" / "paper_executor.py").read_text()
    assert not re.search(r"import (requests|ccxt|httpx|aiohttp|websockets)", src)

def test_latency_no_lookahead():
    ex = PaperExecutor(latency_s=1.0)
    ex.submit(Order("a", "BTC", "buy", 1), now=10.0)
    assert ex.on_book(book(10.5)) == []          # before activation: no fill
    assert len(ex.on_book(book(11.0))) == 1

def test_fees_slippage_costs_visible():
    ex = PaperExecutor(extra_slip_bps=2); pf = Portfolio(1000)
    ex.submit(Order("a", "BTC", "buy", 1), 0)
    f = ex.on_book(book(1))[0]
    assert f.price > 100.1 and f.fee == pytest.approx(f.qty * f.price * 0.001) and f.slippage_cost > 0
    pf.apply_fill(f)
    assert pf.cash == pytest.approx(1000 - f.qty * f.price - f.fee)

def test_partial_fill_by_liquidity():
    ex = PaperExecutor(participation=0.1)
    ex.submit(Order("a", "BTC", "buy", 10), 0)
    f = ex.on_book(book(1, depth=10))[0]
    assert f.qty == pytest.approx(2.0) and ex.orders["a"].status == "partial"   # 10% of 20 units visible

def test_limit_rests_then_fills_only_when_crossed():
    ex = PaperExecutor(); ex.submit(Order("a", "BTC", "buy", 1, "limit", 99.0), 0)
    assert ex.on_book(book(1)) == []                              # ask 100.1 > 99: rests
    assert ex.on_book(book(2, bid=98.9, ask=99.0)) == []          # touching is not through: no fill
    f = ex.on_book(book(3, bid=98.5, ask=98.9))
    assert f and f[0].liquidity == "maker" and f[0].price == 99.0

def test_marketable_limit_pays_taker():
    ex = PaperExecutor(); ex.submit(Order("a", "BTC", "buy", 1, "limit", 100.5), 0)
    f = ex.on_book(book(1))
    assert f and f[0].liquidity == "taker"

def test_idempotent_submit_and_duplicate_fill():
    ex = PaperExecutor(); pf = Portfolio(1000)
    o1 = ex.submit(Order("same", "BTC", "buy", 1), 0); o2 = ex.submit(Order("same", "BTC", "buy", 5), 0)
    assert o1 is o2
    f = ex.on_book(book(1))[0]
    assert pf.apply_fill(f) and not pf.apply_fill(f)

def test_no_overspend_no_short():
    pf = Portfolio(100); ex = PaperExecutor()
    ex.submit(Order("a", "BTC", "buy", 5), 0)
    with pytest.raises(ValueError): pf.apply_fill(ex.on_book(book(1))[0])
    ex.submit(Order("b", "BTC", "sell", 1), 0)
    with pytest.raises(ValueError): pf.apply_fill(ex.on_book(book(1))[0])

def test_pnl_accounting_round_trip_and_restart(tmp_path):
    db = str(tmp_path / "p.db"); pf = Portfolio(1000, db); ex = PaperExecutor()
    ex.submit(Order("b", "BTC", "buy", 2), 0); [pf.apply_fill(f) for f in ex.on_book(book(1))]
    ex.submit(Order("s", "BTC", "sell", 2), 2); [pf.apply_fill(f) for f in ex.on_book(book(3))]
    assert pf.realized < 0                              # round trip loses spread + fees
    assert pf.cash == pytest.approx(1000 + pf.realized)  # flat => cash = capital + net pnl
    pf2 = Portfolio(1000, db)                           # restart: replay
    assert pf2.cash == pytest.approx(pf.cash) and pf2.realized == pytest.approx(pf.realized) and len(pf2.fills) == len(pf.fills)

def test_drawdown_and_halt():
    pf = Portfolio(1000); rk = RiskManager(RiskLimits(max_drawdown_pct=0.05))
    ex = PaperExecutor(); ex.submit(Order("b", "BTC", "buy", 2), 0); [pf.apply_fill(f) for f in ex.on_book(book(1))]
    pf.equity({"BTC": 100.0}); pf.equity({"BTC": 40.0})
    assert pf.max_dd > 0.05
    ok, why = rk.check_order(pf, "buy", "BTC", 0.01, 40, {"BTC": 40.0})
    assert not ok and "halted" in why
    assert rk.check_order(pf, "sell", "BTC", 1, 40, {"BTC": 40.0})[0]      # exits always allowed
    assert not rk.resume(pf, {"BTC": 40.0})[0]

def test_position_and_exposure_limits_and_pause():
    pf = Portfolio(1000); rk = RiskManager()
    assert not rk.check_order(pf, "buy", "BTC", 5, 100, {})[0]             # $500 > 25%
    assert rk.check_order(pf, "buy", "BTC", 1, 100, {})[0]
    rk.paused = True
    assert rk.check_order(pf, "buy", "BTC", 1, 100, {}) == (False, "trading paused")

def test_auth_ratelimit_confirmation(tmp_path):
    a = Authenticator(42, max_per_min=2, audit_path=str(tmp_path / "a.log"))
    assert a.is_authorized(42) and not a.is_authorized(7) and not Authenticator(0).is_authorized(0)
    assert a.rate_ok(100) and a.rate_ok(101) and not a.rate_ok(102) and a.rate_ok(200)
    c = Confirmations(ttl=60); code = c.request("closeall", now=0)
    assert c.confirm("zzzz", now=1) is None and c.confirm(code, now=61) is None
    code = c.request("closeall", now=0); assert c.confirm(code, now=5) == "closeall" and c.confirm(code, now=6) is None

def _bot(tmp_path):
    from engine.trading_engine import TradingEngine
    cfg = load_config({"TELEGRAM_BOT_TOKEN": "123456:" + "A" * 35, "TELEGRAM_AUTHORIZED_USER_ID": "42"})
    pf, rk = Portfolio(1000), RiskManager()
    eng = TradingEngine(pf, rk, ["BTCUSDT"], model_dir=str(tmp_path))
    return PredatorBot(cfg, eng), pf, rk, eng

def test_bot_commands_use_real_state(tmp_path):
    bot, pf, rk, eng = _bot(tmp_path)
    names = "start help status dashboard balance positions performance profit history analysis signals market opportunities confidence risk drawdown exposure pause resume closeall shutdown restart report daily weekly".split()
    for n in names:
        out = bot.answer(n, [])
        assert isinstance(out, str) and out
    assert "SIMULATED" in bot.answer("balance", []) and "$1,000.00" in bot.answer("dashboard", [])
    assert "warming up" in bot.answer("analysis", [])             # no data yet: says so, no invention
    bot.answer("pause", []); assert rk.paused
    assert "resumed" in bot.answer("resume", []) and not rk.paused
    code = re.search(r"/confirm (\w+)", bot.answer("shutdown", [])).group(1)
    assert not eng.stop_event.is_set()
    assert "shutdown" in bot.answer("confirm", [code]).lower() and eng.stop_event.is_set()
    code = re.search(r"/confirm (\w+)", bot.answer("restart", [])).group(1)
    bot.answer("confirm", [code]); assert eng.restart_requested

def test_bot_gate_rejects_strangers(tmp_path):
    bot, *_ = _bot(tmp_path)
    bot.auth.audit_path = str(tmp_path / "audit.jsonl")
    assert not bot._gate(999, "balance") and bot._gate(42, "balance")
