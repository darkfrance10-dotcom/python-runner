from predator.config import Config
from predator.exec.sim import SimExchange

CFG = Config(latency_ms=100, initial_capital=1000.0, max_leverage=5.0)


def book(bid=100.0, ask=100.1, qb=5.0, qa=5.0):
    return [(bid, qb), (bid - 0.1, 10.0), (bid - 0.2, 10.0)], [(ask, qa), (ask + 0.1, 10.0), (ask + 0.2, 10.0)]


def setup():
    ex = SimExchange(CFG); b, a = book(); ex.on_book("X", 0.0, b, a); return ex


def test_limit_does_not_fill_on_touch_until_queue_consumed():
    ex = setup(); o = ex.submit("X", "BUY", 1.0, "LIMIT", price=100.0, ts=0.0)
    ex.on_book("X", 0.2, *book()); assert o.status == "ACCEPTED" and o.queue_ahead == 5.0
    ex.on_trade("X", 0.3, 100.0, 3.0, "SELL"); assert o.filled == 0 and o.queue_ahead == 2.0       # touched: still queued
    ex.on_trade("X", 0.4, 100.0, 2.5, "SELL"); assert abs(o.filled - 0.5) < 1e-9 and o.status == "PARTIAL"   # queue cleared, partial
    ex.on_trade("X", 0.5, 99.9, 5.0, "SELL"); assert o.status == "FILLED" and abs(o.filled - 1.0) < 1e-9     # traded through
    assert ex.qty("X") == 1.0 and abs(ex.fees_paid - 100.0 * CFG.maker_fee) < 1e-9


def test_post_only_rejected_when_crossing_and_latency():
    ex = setup(); o = ex.submit("X", "BUY", 1.0, "LIMIT", price=100.1, ts=0.0)
    ex.on_book("X", 0.05, *book()); assert o.status == "SUBMITTED"        # not yet arrived
    ex.on_book("X", 0.11, *book()); assert o.status == "REJECTED"


def test_market_order_walks_book_and_charges_taker_fee_with_slippage():
    ex = setup(); o = ex.submit("X", "BUY", 8.0, "MARKET", ts=0.0)
    ex.on_book("X", 0.2, *book())
    assert o.status == "FILLED" and abs(o.avg_px - (5 * 100.1 + 3 * 100.2) / 8) < 1e-9
    assert abs(o.fees - 8 * o.avg_px * CFG.taker_fee) < 1e-9 and ex.slippage_paid > 0


def test_partial_market_when_depth_insufficient():
    ex = setup(); o = ex.submit("X", "BUY", 40.0, "MARKET", ts=0.0)
    ex.on_book("X", 0.2, *book()); assert o.filled == 25.0 and o.status == "FILLED" and "partial" in o.reason


def test_roundtrip_pnl_and_closed_trade_record():
    ex = setup(); ex.submit("X", "BUY", 2.0, "MARKET", ts=0.0); ex.on_book("X", 0.2, *book())
    b2, a2 = book(101.0, 101.1)
    ex.on_book("X", 1.0, b2, a2); ex.submit("X", "SELL", 2.0, "MARKET", reduce_only=True, ts=1.0); ex.on_book("X", 1.2, b2, a2)
    assert ex.qty("X") == 0 and len(ex.closed_trades) == 1
    t = ex.closed_trades[0]; assert abs(t["realized"] - (101.0 - 100.1) * 2) < 1e-9
    fees = 2 * 100.1 * CFG.taker_fee + 2 * 101.0 * CFG.taker_fee
    assert abs(t["fees"] - fees) < 1e-9 and abs(ex.cash - (1000 + t["realized"] - fees)) < 1e-9   # entry fee counted exactly ONCE


def test_stop_market_triggers_and_executes():
    ex = setup(); ex.submit("X", "BUY", 1.0, "MARKET", ts=0.0); ex.on_book("X", 0.2, *book())
    st = ex.submit("X", "SELL", 1.0, "STOP_MARKET", price=99.5, reduce_only=True, ts=0.2); ex.on_book("X", 0.4, *book())
    assert st.status == "ACCEPTED"
    b, a = book(99.3, 99.4); ex.on_book("X", 1.0, b, a)     # price falls through stop -> triggers (re-latency)
    ex.on_book("X", 1.2, b, a); assert ex.qty("X") == 0
    assert ex.closed_trades[0]["realized"] < 0


def test_reduce_only_clipped_and_margin_reject():
    ex = setup(); o = ex.submit("X", "BUY", 1000.0, "MARKET", ts=0.0); ex.on_book("X", 0.2, *book())
    assert o.status == "REJECTED" and "margin" in o.reason
    ex.submit("X", "BUY", 1.0, "MARKET", ts=0.2); ex.on_book("X", 0.4, *book())
    r = ex.submit("X", "SELL", 5.0, "MARKET", reduce_only=True, ts=0.4); ex.on_book("X", 0.6, *book())
    assert abs(r.filled - 1.0) < 1e-9 and ex.qty("X") == 0


def test_funding_applied_once_per_boundary():
    ex = setup(); ex.submit("X", "BUY", 1.0, "MARKET", ts=0.0); ex.on_book("X", 0.2, *book())
    ex.on_mark("X", 28790.0, 100.0, 0.0001, 28800.0); c0 = ex.cash
    ex.on_mark("X", 28801.0, 100.0, 0.0001, 57600.0); assert abs((c0 - ex.cash) - 100.0 * 0.0001) < 1e-9
    ex.on_mark("X", 28802.0, 100.0, 0.0001, 57600.0); assert abs((c0 - ex.cash) - 100.0 * 0.0001) < 1e-9   # not applied twice


def test_cancel_with_latency_can_still_fill_before_effect():
    ex = setup(); o = ex.submit("X", "BUY", 1.0, "LIMIT", price=100.0, ts=0.0); ex.on_book("X", 0.2, *book())
    ex.cancel(o.oid, 0.3); ex.on_trade("X", 0.35, 99.9, 1.0, "SELL")     # trade through before cancel takes effect
    assert o.status == "FILLED"
