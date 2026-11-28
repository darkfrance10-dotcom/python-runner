"""Ported verbatim from the Claude delivery (incoming/stage1-claude/tests/test_core.py);
only the import prefix changed (predator.* -> core.*) after the layout decision.
The no-lookahead and control tests are permanent regression tests."""
import pytest
from core.config import Config
from core.execution import walk_book, PaperAccount
from core.survivor import Survivor
from core.replay import synthetic
from core.lpi import LPI
from core.types import Tick

def tk(ts, bid, ask, size=1.0):
    return Tick(ts, ((bid, size), (bid - .01, size)), ((ask, size), (ask + .01, size)), 0, 0)

def test_live_refused():
    with pytest.raises(RuntimeError): Config(live_trading_enabled=True)
    with pytest.raises(RuntimeError): Config(trading_mode="LIVE")

def test_walk_book_partial():
    f, px = walk_book(((100, 1), (101, 1)), 3)
    assert f == 2 and px == pytest.approx(100.5)

def test_fill_uses_execution_tick_book_and_fees():
    a = PaperAccount(1000, 0.0004)
    a.open(1, 1.0, tk(5, 99.99, 100.0), 99, 101)
    assert a.pos.entry == 100.0
    a.close(tk(9, 101.0, 101.01), "t")
    assert a.ledger[0]["pnl"] == pytest.approx(1.0 - 0.0004 * (100 + 101))

def test_survivor_latches_on_drawdown_and_vetoes():
    s = Survivor(Config())
    assert s.size(1000, 1000, 100, 0.1, False) > 0
    assert s.size(880, 1000, 100, 0.1, False) == 0 and s.halted
    assert s.size(1000, 1000, 100, 0.1, False) == 0      # stays halted
    assert s.size(1000, 1000, 100, 0.1, True) == 0

def test_leverage_and_risk_caps():
    s = Survivor(Config())
    q = s.size(1000, 1000, 100, 0.001, False)           # tiny stop -> leverage cap binds
    assert q * 100 <= 1000 * 3 + 1e-9

def test_replay_deterministic():
    assert list(synthetic(7, 50)) == list(synthetic(7, 50))

def test_lpi_no_lookahead():
    """Prediction at ts must not change if future ticks change."""
    a, b = list(synthetic(1, 300)), list(synthetic(1, 300))
    b[250:] = list(synthetic(99, 300))[250:]
    la, lb = LPI(30), LPI(30)
    pa = [la.step(t) for t in a[:250]]; pb = [lb.step(t) for t in b[:250]]
    assert pa == pb
