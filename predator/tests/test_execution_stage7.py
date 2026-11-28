"""Stage 7 tests: advanced execution engine (Part 9).

- 7a fill-record bug regression (Stage 6 §12.7): fill records carry the
  FILLED qty (``qty`` / ``filled_qty``), the requested qty stays separate
  (``requested_qty``); SURVIVOR / ARBITER notionals match the filled
  notional after a partial fill.
- Order types: market + limit (strict trade-through for resting limits,
  touch != fill), taker vs maker fees, GTC / IOC / FOK.
- Queue-priority approximation (depth ahead at the limit level, consumed
  by the tick's opposing aggressive volume — labelled an approximation).
- Market impact: linear in the participation rate, charged to subsequent
  fills in the same window; monotonic (larger participation -> worse
  average price).
- Latency: an order decided at tick t fills on the book at t+latency,
  never on the decision tick's book.
- Funding: accrual from a canned rate; a missing rate is recorded as
  unavailable and charges 0 — never invented.
- TWAP splitter vs immediate market execution on cost (synthetic book).
- No-lookahead: a fill on tick t is unchanged when later ticks change.
- End to end (SYNTHETIC): ARBITER BUY -> SURVIVOR approve -> EXECUTION
  partial fill on a thin book -> SURVIVOR notional matches filled.
- Veto coverage for the new order types / paths (forged limit + TWAP
  approvals are rejected; the gate is the same single entry point).

No real network anywhere. Cwd-independent (tmp_path + Path(__file__)
only) and proxy-proof (conftest sanitizer). All market results are
SYNTHETIC (deterministic books, planted edges) and labeled as such.
"""
import asyncio

import pytest

from core.agents import (ArbiterAgent, EvaluatorAgent, ExecutionAgent,
                         FlowAgent, HunterAgent, LiquidityAgent, RadarAgent,
                         SurvivorAgent)
from core.agents.bus import MessageBus
from core.agents.messages import (TOPIC_APPROVED, TOPIC_CONSENSUS,
                                  TOPIC_FILL, TOPIC_FUNDING, TOPIC_LIQUIDITY,
                                  TOPIC_SNAPSHOT, TOPIC_VETO, new_message)
from core.agents.orchestrator import Orchestrator
from core.config import Config
from core.execution_engine import (BookView, ExecutionEngine, Fill, Order,
                                   WorkingOrder, split_twap)
from core.survivor import Survivor
from core.types import Tick


def _run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------- builders
def _book5(mid=100.0, bid_q=5.0, ask_q=5.0, buy=5.0, sell=5.0, ts=0):
    bids = tuple((mid - 0.005 - i * 0.01, bid_q) for i in range(5))
    asks = tuple((mid + 0.005 + i * 0.01, ask_q) for i in range(5))
    return BookView(ts=ts, bids=bids, asks=asks, buy_vol=buy, sell_vol=sell)


def _snap(ts, book, symbol="BTCUSDT"):
    return new_message("radar", TOPIC_SNAPSHOT, {
        "symbol": symbol, "ts": ts, "mid": book.mid,
        "bids": [list(l) for l in book.bids],
        "asks": [list(l) for l in book.asks],
        "buy_vol": book.buy_vol, "sell_vol": book.sell_vol,
        "spread_bps": 1.0,
        "feed": {"symbol": symbol, "data_ok": True, "staleness_s": 0.0,
                 "n_events": 1, "gaps": 0}}, ts=float(ts))


def _approved(ts=70, qty=6.0, side=1, **over):
    d = {"symbol": "BTCUSDT", "ts": ts,
         "action": "BUY" if side > 0 else "SELL", "side": side, "qty": qty,
         "price_ref": 100.0, "stop_dist": 0.25, "survivor_approved": True,
         "decision_id": "d1"}
    d.update(over)
    return d


def _order(qty=6.0, side=1, order_type="market", limit=None, tif="GTC",
           decision_ts=70, latency_ticks=1, twap=1):
    return Order(order_id="o1", symbol="BTCUSDT", side=side, qty=qty,
                 order_type=order_type, limit_price=limit, tif=tif,
                 decision_ts=decision_ts, latency_ticks=latency_ticks,
                 twap_slices=twap)


def _exec_orch(with_survivor=False):
    bus = MessageBus()
    orch = Orchestrator(bus)
    execution = ExecutionAgent()
    orch.register(execution)
    survivor = None
    if with_survivor:
        survivor = SurvivorAgent()
        orch.register(survivor)
    return bus, orch, execution, survivor


def _tick(ts, mid=100.0, buy=5.0, sell=5.0, bid_q=5.0, ask_q=5.0):
    bids = tuple((mid - 0.005 - i * 0.01, bid_q) for i in range(5))
    asks = tuple((mid + 0.005 + i * 0.01, ask_q) for i in range(5))
    return Tick(ts, bids, asks, buy, sell)


def _consensus(ts=70, p_up=0.9):
    return {"symbol": "BTCUSDT", "ts": ts, "tradeable": True,
            "direction": "UP", "p_up": p_up, "p_down": round(1 - p_up, 3),
            "chosen_horizon": "very_short",
            "confidence_interval": [0.8, 0.98], "expected_move_bps": 12.0,
            "uncertainty": 0.09, "model_disagreement": 0.05,
            "regime": ["ACTIVE", 0.7], "all_horizons": {"very_short": p_up},
            "reason": ""}


def _liq(ts=0, mid=100.0):
    return {"symbol": "BTCUSDT", "ts": ts, "mid": mid,
            "bid_depth": 25.0, "ask_depth": 25.0, "imbalance": 0.0,
            "spread_bps": 1.0, "top_bid_share": 0.2, "top_ask_share": 0.2,
            "depth_delta_proxy": 0.0, "cancel_proxy": 0.0,
            "replenishment": 0.0}


# ------------------------------------------------------- config
def test_stage7_config_defaults():
    cfg = Config()
    assert cfg.maker_fee == pytest.approx(0.0002)
    assert cfg.taker_fee == pytest.approx(0.0004)
    assert cfg.impact_kappa_bps == pytest.approx(10.0)
    assert cfg.twap_participation == pytest.approx(0.10)
    assert cfg.funding_interval_s == pytest.approx(28800.0)
    with pytest.raises(ValueError):
        Config(maker_fee=-0.001)
    with pytest.raises(ValueError):
        Config(twap_participation=0.0)


# ------------------------------------------------------- market fills (pure engine)
def test_market_walk_partial_fill_thin_book():
    eng = ExecutionEngine()
    book = _book5(ask_q=1.0, ts=71)  # 5.0 total ask depth
    fill = eng.execute_market(_order(qty=6.0), book)
    assert fill.filled_qty == pytest.approx(5.0)
    assert fill.qty == fill.filled_qty  # qty IS the filled qty (7a)
    assert fill.requested_qty == pytest.approx(6.0)
    assert fill.remaining_qty == pytest.approx(1.0)
    assert fill.status == "PARTIALLY_FILLED"
    # Walk: 1.0 each at 100.005 / .015 / .025 / .035 / .045 -> avg 100.025.
    assert fill.avg_price == pytest.approx(100.025)
    assert fill.fee == pytest.approx(5.0 * 100.025 * 0.0004)
    assert fill.fee_rate == pytest.approx(0.0004)
    assert fill.liquidity == "taker"
    assert fill.slippage_bps == pytest.approx(2.5)  # (100.025-100)/100
    assert fill.impact_bps == pytest.approx(0.0)  # first fill: no impact yet
    assert fill.participation == pytest.approx(1.0)  # took the whole side


def test_market_no_liquidity_rejected():
    eng = ExecutionEngine()
    book = BookView(ts=71, bids=((99.995, 5.0),), asks=(), buy_vol=0.0,
                    sell_vol=0.0)
    fill = eng.execute_market(_order(qty=6.0), book)
    assert fill.filled_qty == 0.0 and fill.status == "REJECTED"
    assert fill.fee == 0.0 and fill.remaining_qty == pytest.approx(6.0)


def test_market_slippage_measured_vs_execution_book_mid():
    # Fresh engine per call: a second fill in the SAME window would pay
    # the first fill's impact (tested separately) — slippage here is the
    # pure walk cost vs each execution book's own mid.
    f100 = ExecutionEngine().execute_market(_order(qty=6.0),
                                            _book5(mid=100.0, ts=71))
    # Same book SHAPE at 2x prices (offsets doubled, so the shape scales).
    bids200 = tuple((200.0 - 0.01 - i * 0.02, 5.0) for i in range(5))
    asks200 = tuple((200.0 + 0.01 + i * 0.02, 5.0) for i in range(5))
    book200 = BookView(ts=71, bids=bids200, asks=asks200,
                       buy_vol=5.0, sell_vol=5.0)
    f200 = ExecutionEngine().execute_market(_order(qty=6.0), book200)
    # Same book shape at 2x prices -> same slippage in bps (scale-free).
    assert f100.slippage_bps == pytest.approx(f200.slippage_bps)
    assert f100.slippage_bps == pytest.approx(f100.walk_slippage_bps)
    assert f100.avg_price == pytest.approx(100.0066667, abs=1e-6)


def test_order_validation():
    with pytest.raises(ValueError):
        _order(qty=0.0)
    with pytest.raises(ValueError):
        Order(order_id="x", symbol="BTCUSDT", side=0, qty=1.0)
    with pytest.raises(ValueError):
        Order(order_id="x", symbol="BTCUSDT", side=1, qty=1.0,
              order_type="limit", limit_price=None)
    with pytest.raises(ValueError):
        _order(tif="DAY")
    assert _order(decision_ts=70, latency_ticks=1).arrival_ts == 71


# ------------------------------------------------------- limit orders (pure engine)
def test_limit_arrival_marketable_is_taker():
    eng = ExecutionEngine()
    w = WorkingOrder(order=_order(qty=2.0, order_type="limit", limit=100.05))
    fill = eng.evaluate_limit(w, _book5(ts=71))  # ask 100.005 <= 100.05
    assert fill is not None and fill.filled_qty == pytest.approx(2.0)
    assert fill.liquidity == "taker"
    assert fill.fee_rate == pytest.approx(0.0004)
    assert fill.status == "FILLED"


def test_limit_resting_touch_does_not_fill_then_strict_through_fills_maker():
    eng = ExecutionEngine()
    w = WorkingOrder(order=_order(qty=2.0, order_type="limit", limit=100.0))
    # Arrival: ask 100.01 > limit -> not marketable, rests.
    assert eng.evaluate_limit(w, _book5(ts=71, ask_q=5.0)) is None
    assert w.rested is True and w.queue_ahead == pytest.approx(0.0)
    # Touch: ask exactly 100.00 for three ticks -> still no fill.
    for ts in (72, 73, 74):
        book = BookView(ts=ts, bids=((99.99, 5.0), (99.98, 5.0)),
                        asks=((100.00, 5.0), (100.01, 5.0)),
                        buy_vol=5.0, sell_vol=5.0)
        assert eng.evaluate_limit(w, book) is None, ts
    assert w.filled == 0.0
    # Strict trade-through: ask 99.99 < 100.00, sell volume consumes the
    # (empty) queue ahead -> maker fill AT the limit price.
    book = BookView(ts=75, bids=((99.99, 5.0),), asks=((99.99, 5.0),),
                    buy_vol=5.0, sell_vol=5.0)
    fill = eng.evaluate_limit(w, book)
    assert fill is not None and fill.filled_qty == pytest.approx(2.0)
    assert fill.avg_price == pytest.approx(100.0)
    assert fill.liquidity == "maker"
    assert fill.fee_rate == pytest.approx(0.0002)
    assert fill.status == "FILLED"


def test_limit_queue_priority_later_order_behind_earlier_depth():
    eng = ExecutionEngine()
    # Bids at/above the 100.00 limit: 8.0 ahead of us when we rest.
    bids = ((100.00, 8.0), (99.99, 5.0))
    asks = ((100.01, 5.0), (100.02, 5.0))
    w = WorkingOrder(order=_order(qty=2.0, order_type="limit", limit=100.0))
    assert eng.evaluate_limit(w, BookView(ts=71, bids=bids, asks=asks,
                                          buy_vol=5.0, sell_vol=5.0)) is None
    assert w.queue_ahead == pytest.approx(8.0)
    # Tick 2: market trades through (ask 99.99) but sell volume 5.0 only
    # eats part of the 8.0 ahead -> no fill, queue ahead drops to 3.0.
    book2 = BookView(ts=72, bids=bids, asks=((99.99, 5.0),),
                     buy_vol=5.0, sell_vol=5.0)
    assert eng.evaluate_limit(w, book2) is None
    assert w.queue_ahead == pytest.approx(3.0)
    # Tick 3: another 5.0 of sell volume clears the remaining 3.0 ahead
    # and reaches us for 2.0 -> maker fill at the limit.
    book3 = BookView(ts=73, bids=bids, asks=((99.99, 5.0),),
                     buy_vol=5.0, sell_vol=5.0)
    fill = eng.evaluate_limit(w, book3)
    assert fill is not None and fill.filled_qty == pytest.approx(2.0)
    assert fill.avg_price == pytest.approx(100.0)
    assert fill.queue_ahead == pytest.approx(0.0)


def test_limit_fok_arrival_fillable_gate():
    eng = ExecutionEngine()
    # Only 2.0 marketable at/below the 100.05 limit (next ask 100.06).
    book = BookView(ts=71, bids=((99.995, 5.0),),
                    asks=((100.005, 2.0), (100.06, 5.0), (100.07, 5.0)),
                    buy_vol=5.0, sell_vol=5.0)
    order = _order(qty=6.0, order_type="limit", limit=100.05, tif="FOK")
    assert eng.arrival_fillable_qty(order, book) == pytest.approx(2.0)
    assert eng.arrival_fillable_qty(_order(qty=6.0), _book5(ts=71)) \
        == pytest.approx(6.0)


# ------------------------------------------------------- market impact (pure engine)
def test_market_impact_monotonic_in_participation():
    eng = ExecutionEngine(impact_kappa_bps=10.0)
    book = _book5(ts=71)  # 25.0 offered on the ask side
    eng.begin_window("BTCUSDT")
    # Child A takes 50% of the side: no impact on itself, adds 5 bps.
    a = eng.execute_market(_order(qty=12.5), book, qty=12.5)
    assert a.impact_bps == pytest.approx(0.0)
    assert a.participation == pytest.approx(0.5)
    # Child B, same book and size, pays the 5 bps A left behind.
    b = eng.execute_market(_order(qty=12.5), book, qty=12.5)
    assert b.impact_bps == pytest.approx(5.0)
    assert b.avg_price > a.avg_price
    assert b.slippage_bps == pytest.approx(
        b.walk_slippage_bps + 5.0, abs=0.01)
    # A bigger first fill leaves a bigger impact on the next one.
    eng2 = ExecutionEngine(impact_kappa_bps=10.0)
    eng2.begin_window("BTCUSDT")
    big = eng2.execute_market(_order(qty=25.0), book, qty=25.0)
    nxt = eng2.execute_market(_order(qty=1.0), book, qty=1.0)
    assert big.participation == pytest.approx(1.0)
    assert nxt.impact_bps == pytest.approx(10.0)
    assert nxt.impact_bps > b.impact_bps
    eng.end_window("BTCUSDT")
    assert eng.window_impact_bps("BTCUSDT") == 0.0


def test_market_impact_zero_when_kappa_zero():
    eng = ExecutionEngine(impact_kappa_bps=0.0)
    eng.begin_window("BTCUSDT")
    book = _book5(ts=71)
    eng.execute_market(_order(qty=12.5), book, qty=12.5)
    nxt = eng.execute_market(_order(qty=12.5), book, qty=12.5)
    assert nxt.impact_bps == pytest.approx(0.0)


def test_no_lookahead_fill_unchanged_when_future_book_changes():
    # The fill on tick 71 must not depend on what tick 72's book looks
    # like — the engine only ever sees one book per call.
    order = _order(qty=6.0)
    book71 = _book5(ts=71)
    deep72 = _book5(ts=72, ask_q=50.0)
    thin72 = BookView(ts=72, bids=((99.995, 1.0),),
                      asks=((100.005, 0.1),), buy_vol=0.0, sell_vol=0.0)
    eng_a, eng_b = ExecutionEngine(), ExecutionEngine()
    fa = eng_a.execute_market(order, book71)
    eng_b.execute_market(order, deep72)  # a "future" book, seen first
    eng_b.begin_window("BTCUSDT")        # fresh window, as a new order gets
    fb = eng_b.execute_market(order, book71)
    assert fa.to_dict() == fb.to_dict()
    eng_c = ExecutionEngine()
    eng_c.execute_market(order, thin72)
    eng_c.begin_window("BTCUSDT")
    fc = eng_c.execute_market(order, book71)
    assert fa.to_dict() == fc.to_dict()


# ------------------------------------------------------- funding (pure ledger)
def test_funding_accrual_canned_rate():
    eng = ExecutionEngine()
    long_pay = eng.funding.accrue("BTCUSDT", 1, 6.0, 100.0, 0.0001, 1000.0)
    assert long_pay["status"] == "accrued"
    assert long_pay["payment"] == pytest.approx(0.06)  # 6*100*0.0001
    short_pay = eng.funding.accrue("BTCUSDT", -1, 6.0, 100.0, 0.0001, 1000.0)
    assert short_pay["payment"] == pytest.approx(-0.06)  # short receives
    neg = eng.funding.accrue("BTCUSDT", 1, 6.0, 100.0, -0.0002, 2000.0)
    assert neg["payment"] == pytest.approx(-0.12)  # negative rate pays longs
    assert eng.funding.total_paid == pytest.approx(-0.12)


def test_funding_unavailable_records_honestly():
    eng = ExecutionEngine()
    rec = eng.funding.accrue("BTCUSDT", 1, 6.0, 100.0, None, 1000.0)
    assert rec["status"] == "unavailable"
    assert rec["payment"] == 0.0 and rec["rate"] is None
    assert "never invented" in rec["note"]
    assert eng.funding.unavailable == 1
    assert eng.funding.total_paid == 0.0


# ------------------------------------------------------- TWAP splitter
def test_twap_split_sums_exactly():
    assert split_twap(6.0, 4) == pytest.approx([1.5, 1.5, 1.5, 1.5])
    assert sum(split_twap(10.0, 3)) == pytest.approx(10.0)
    assert split_twap(6.0, 1) == [6.0]
    with pytest.raises(ValueError):
        split_twap(6.0, 0)


def test_twap_vs_immediate_cost_on_synthetic_book():
    """SYNTHETIC. A ladder book: thin cheap top, expensive deep levels.
    Immediate 6.0 walks the whole ladder; TWAP (4 x 1.5, 10% cap) re-takes
    the cheap top each tick. The saving is measured under the paper-book
    assumption that the book replenishes between ticks (each child sees a
    fresh snapshot) — on a real book the saving would be smaller, because
    child 1 consumes top depth; the model does not deplete the book
    across ticks (AUDIT.md §13)."""
    asks = ((100.005, 1.0), (100.05, 1.0), (100.20, 1.0), (100.50, 1.0),
            (101.00, 20.0))
    bids = ((99.995, 5.0), (99.985, 5.0))
    book = BookView(ts=71, bids=bids, asks=asks, buy_vol=5.0, sell_vol=5.0)
    eng = ExecutionEngine(impact_kappa_bps=10.0, twap_participation=0.10)
    immediate = eng.execute_market(_order(qty=6.0), book)
    assert immediate.avg_price == pytest.approx(100.4591667, abs=1e-6)
    assert immediate.slippage_bps == pytest.approx(45.92, abs=0.01)
    # TWAP: 4 children on the same (replenished) book, one per tick.
    eng.begin_window("BTCUSDT")
    children = []
    for i in range(4):
        child = eng.execute_market(_order(qty=1.5), book, qty=1.5,
                                   max_participation=0.10, twap_child=i + 1)
        children.append(child)
    assert [c.filled_qty for c in children] == [1.5, 1.5, 1.5, 1.5]
    assert all(c.participation <= 0.10 + 1e-9 for c in children)
    twap_avg = sum(c.avg_price * c.filled_qty for c in children) / 6.0
    assert twap_avg == pytest.approx(100.029377, abs=1e-5)
    # TWAP is ~43 bps cheaper than immediate on this ladder — the saving
    # comes from not walking the expensive deep levels at once.
    assert twap_avg < immediate.avg_price
    assert immediate.slippage_bps - children[0].slippage_bps > 40.0
    # ...but the impact accumulates: each later child pays more than the
    # first (monotonic worsening inside the window).
    avgs = [c.avg_price for c in children]
    assert avgs == sorted(avgs) and len(set(avgs)) == 4


# ------------------------------------------------------- 7a: fill-record bug (agent)
def test_fill_record_bug_regression_partial_fill_notional():
    """Stage 6 §12.7: the fill record used to carry the REQUESTED qty
    (6.0) while the book only filled 5.0. Now qty == filled qty and
    SURVIVOR's tracked notional equals the filled notional."""
    bus, orch, execution, survivor = _exec_orch(with_survivor=True)
    fill_q = bus.subscribe(TOPIC_FILL, "probe")

    async def drive():
        bus.publish(new_message("survivor", TOPIC_APPROVED,
                                _approved(ts=70, qty=6.0), ts=70.0))
        await orch.pump()
        # Execution tick: thin book, 5.0 total ask depth.
        bus.publish(_snap(71, _book5(ts=71, ask_q=1.0)))
        await orch.pump()
    _run(drive())
    assert execution.acct.pos is not None
    assert execution.acct.pos.qty == pytest.approx(5.0)  # filled, not 6.0
    fill = execution.fills[0]
    assert fill["kind"] == "open"
    assert fill["qty"] == pytest.approx(5.0)
    assert fill["filled_qty"] == pytest.approx(5.0)
    assert fill["requested_qty"] == pytest.approx(6.0)
    assert fill["remaining_qty"] == pytest.approx(1.0)
    assert fill["status"] == "PARTIALLY_FILLED"
    assert fill["avg_price"] == pytest.approx(100.025)
    probe = fill_q.get_nowait().payload
    assert probe["qty"] == pytest.approx(5.0)
    # SURVIVOR tracks the FILLED notional, not the requested one.
    pos = survivor.sv.positions["BTCUSDT"]
    assert pos["qty"] == pytest.approx(5.0)
    assert pos["notional"] == pytest.approx(5.0 * 100.025)
    assert pos["notional"] < 6.0 * 100.025  # strictly below requested


def test_agent_latency_never_fills_on_decision_tick():
    bus, orch, execution, _ = _exec_orch()

    async def drive():
        bus.publish(new_message("survivor", TOPIC_APPROVED,
                                _approved(ts=70, qty=6.0), ts=70.0))
        await orch.pump()
        bus.publish(_snap(70, _book5(ts=70)))  # decision tick's own book
        await orch.pump()
        assert execution.fills == [] and execution.acct.pos is None
        bus.publish(_snap(71, _book5(ts=71)))  # arrival tick: fills
        await orch.pump()
    _run(drive())
    assert len(execution.fills) == 1
    assert execution.fills[0]["ts"] == 71
    assert execution.fills[0]["qty"] == pytest.approx(6.0)


def test_agent_no_lookahead_later_book_change_does_not_change_fill():
    """Two runs: the tick-71 fill is identical whether the tick-72 book
    is deep or nearly empty — the agent never peeks at later ticks."""
    def run_with_later_book(later):
        bus, orch, execution, _ = _exec_orch()

        async def drive():
            bus.publish(new_message("survivor", TOPIC_APPROVED,
                                    _approved(ts=70, qty=6.0), ts=70.0))
            await orch.pump()
            bus.publish(_snap(71, _book5(ts=71)))
            await orch.pump()
            bus.publish(_snap(72, later))
            await orch.pump()
        _run(drive())
        return execution.fills[0]

    deep = _book5(ts=72, ask_q=50.0)
    thin = BookView(ts=72, bids=((99.995, 1.0),), asks=((100.005, 0.1),),
                    buy_vol=0.0, sell_vol=0.0)
    fa, fb = run_with_later_book(deep), run_with_later_book(thin)
    fa.pop("order_id")
    fb.pop("order_id")  # auto-generated ids differ per run; the FILL must not
    assert fa == fb


# ------------------------------------------------------- agent: limit / TIF
def test_agent_limit_touch_no_fill_then_strict_through_fills():
    bus, orch, execution, _ = _exec_orch()

    async def drive():
        bus.publish(new_message("survivor", TOPIC_APPROVED,
                                _approved(ts=70, qty=2.0, order_type="limit",
                                          limit_price=100.0, tif="GTC"),
                                ts=70.0))
        await orch.pump()
        # Arrival: ask 100.01 > limit -> rests (WORKING, no fill).
        bus.publish(_snap(71, _book5(ts=71)))
        await orch.pump()
        # Touch: ask exactly 100.00 -> still no fill.
        touch = BookView(ts=72, bids=((99.99, 5.0), (99.98, 5.0)),
                         asks=((100.00, 5.0), (100.01, 5.0)),
                         buy_vol=5.0, sell_vol=5.0)
        bus.publish(_snap(72, touch))
        await orch.pump()
        assert execution.acct.pos is None
        assert any(f["status"] == "WORKING" for f in execution.fills)
        # Strict trade-through: ask 99.99 < 100.00 -> maker fill at limit.
        through = BookView(ts=73, bids=((99.99, 5.0),),
                           asks=((99.99, 5.0),), buy_vol=5.0, sell_vol=5.0)
        bus.publish(_snap(73, through))
        await orch.pump()
    _run(drive())
    opens = [f for f in execution.fills if f["kind"] == "open"]
    assert len(opens) == 1
    assert opens[0]["qty"] == pytest.approx(2.0)
    assert opens[0]["avg_price"] == pytest.approx(100.0)
    assert opens[0]["liquidity"] == "maker"
    assert opens[0]["fee_rate"] == pytest.approx(0.0002)
    assert opens[0]["status"] == "FILLED"
    assert execution.acct.pos.qty == pytest.approx(2.0)


def test_agent_limit_ioc_partial_then_cancelled():
    bus, orch, execution, _ = _exec_orch()

    async def drive():
        bus.publish(new_message("survivor", TOPIC_APPROVED,
                                _approved(ts=70, qty=6.0, order_type="limit",
                                          limit_price=100.05, tif="IOC"),
                                ts=70.0))
        await orch.pump()
        # Only 2.0 marketable at/below the limit (next ask 100.06).
        book = BookView(ts=71, bids=((99.995, 5.0),),
                        asks=((100.005, 2.0), (100.06, 5.0), (100.07, 5.0)),
                        buy_vol=5.0, sell_vol=5.0)
        bus.publish(_snap(71, book))
        await orch.pump()
        # A later through-book must NOT fill the cancelled remainder.
        bus.publish(_snap(72, _book5(ts=72)))
        await orch.pump()
    _run(drive())
    opens = [f for f in execution.fills if f["kind"] == "open"]
    assert len(opens) == 1
    assert opens[0]["qty"] == pytest.approx(2.0)
    assert opens[0]["remaining_qty"] == pytest.approx(4.0)
    assert opens[0]["status"] == "CANCELLED"
    assert "IOC" in opens[0]["note"]
    assert execution.acct.pos.qty == pytest.approx(2.0)


def test_agent_limit_fok_all_or_nothing():
    bus, orch, execution, _ = _exec_orch()

    async def drive():
        bus.publish(new_message("survivor", TOPIC_APPROVED,
                                _approved(ts=70, qty=6.0, order_type="limit",
                                          limit_price=100.05, tif="FOK"),
                                ts=70.0))
        await orch.pump()
        book = BookView(ts=71, bids=((99.995, 5.0),),
                        asks=((100.005, 2.0), (100.06, 5.0), (100.07, 5.0)),
                        buy_vol=5.0, sell_vol=5.0)
        bus.publish(_snap(71, book))
        await orch.pump()
    _run(drive())
    assert len(execution.fills) == 1
    assert execution.fills[0]["qty"] == 0.0
    assert execution.fills[0]["status"] == "CANCELLED"
    assert execution.acct.pos is None


def test_agent_limit_gtc_partial_rests_then_completes():
    bus, orch, execution, _ = _exec_orch()

    async def drive():
        bus.publish(new_message("survivor", TOPIC_APPROVED,
                                _approved(ts=70, qty=6.0, order_type="limit",
                                          limit_price=100.05, tif="GTC"),
                                ts=70.0))
        await orch.pump()
        # Arrival: 2.0 marketable as taker, remainder rests.
        book1 = BookView(ts=71, bids=((99.995, 5.0),),
                         asks=((100.005, 2.0), (100.06, 5.0), (100.07, 5.0)),
                         buy_vol=5.0, sell_vol=5.0)
        bus.publish(_snap(71, book1))
        await orch.pump()
        assert execution.fills[-1]["status"] == "PARTIALLY_FILLED"
        assert execution.acct.pos.qty == pytest.approx(2.0)
        # Tick 2: ask above the limit -> not marketable, rests (WORKING).
        book2 = BookView(ts=72, bids=((99.995, 5.0),),
                         asks=((100.06, 5.0), (100.07, 5.0)),
                         buy_vol=5.0, sell_vol=5.0)
        bus.publish(_snap(72, book2))
        await orch.pump()
        # Tick 3: strict trade-through at 100.04 with sell volume ->
        # maker fill of the remaining 4.0 at the limit.
        book3 = BookView(ts=73, bids=((99.995, 5.0),),
                         asks=((100.04, 5.0), (100.05, 5.0)),
                         buy_vol=5.0, sell_vol=5.0)
        bus.publish(_snap(73, book3))
        await orch.pump()
    _run(drive())
    opens = [f for f in execution.fills if f["kind"] == "open"]
    assert [o["qty"] for o in opens] == pytest.approx([2.0, 4.0])
    assert opens[0]["liquidity"] == "taker"
    assert opens[1]["liquidity"] == "maker"
    assert opens[1]["avg_price"] == pytest.approx(100.05)
    assert opens[1]["status"] == "FILLED"
    assert execution.acct.pos.qty == pytest.approx(6.0)
    # Weighted-average entry: (2*100.005 + 4*100.05) / 6.
    assert execution.acct.pos.entry == pytest.approx(100.035)


# ------------------------------------------------------- agent: TWAP
def test_agent_twap_splits_across_ticks_under_participation_cap():
    bus, orch, execution, survivor = _exec_orch(with_survivor=True)
    asks = ((100.005, 1.0), (100.05, 1.0), (100.20, 1.0), (100.50, 1.0),
            (101.00, 20.0))
    bids = ((99.995, 5.0), (99.985, 5.0))

    async def drive():
        bus.publish(new_message("survivor", TOPIC_APPROVED,
                                _approved(ts=70, qty=6.0, execution="twap",
                                          twap_slices=4), ts=70.0))
        await orch.pump()
        for ts in (71, 72, 73, 74):
            book = BookView(ts=ts, bids=bids, asks=asks,
                            buy_vol=5.0, sell_vol=5.0)
            bus.publish(_snap(ts, book))
            await orch.pump()
    _run(drive())
    opens = [f for f in execution.fills if f["kind"] == "open"]
    assert len(opens) == 4
    assert [o["qty"] for o in opens] == pytest.approx([1.5, 1.5, 1.5, 1.5])
    assert [o["twap_child"] for o in opens] == [1, 2, 3, 4]
    assert all(o["participation"] <= 0.10 + 1e-9 for o in opens)
    assert [o["status"] for o in opens] == ["PARTIALLY_FILLED"] * 3 + ["FILLED"]
    assert execution.acct.pos.qty == pytest.approx(6.0)
    # SURVIVOR accumulated all four children (not just the last one).
    pos = survivor.sv.positions["BTCUSDT"]
    assert pos["qty"] == pytest.approx(6.0)
    assert pos["notional"] == pytest.approx(
        sum(o["qty"] * o["avg_price"] for o in opens))
    # TWAP avg beats the immediate walk of the same ladder (45.9 bps).
    twap_avg = sum(o["qty"] * o["avg_price"] for o in opens) / 6.0
    assert twap_avg == pytest.approx(100.029377, abs=1e-5)
    assert twap_avg < 100.4591667


def test_survivor_on_fill_accumulates_children():
    sv = Survivor(Config())
    sv.on_fill("BTCUSDT", 1, 1.5, 100.0, kind="open")
    sv.on_fill("BTCUSDT", 1, 1.5, 101.0, kind="open")
    pos = sv.positions["BTCUSDT"]
    assert pos["qty"] == pytest.approx(3.0)
    assert pos["entry"] == pytest.approx(100.5)
    assert pos["notional"] == pytest.approx(301.5)
    sv.on_fill("BTCUSDT", 1, 3.0, 100.5, kind="close")
    assert sv.positions == {}


# ------------------------------------------------------- agent: funding
def test_agent_funding_accrual_and_unavailable():
    bus, orch, execution, _ = _exec_orch()

    async def drive():
        # No position yet: funding is a no-op (nothing to charge).
        bus.publish(new_message("radar", TOPIC_FUNDING,
                                {"symbol": "BTCUSDT", "rate": 0.0001,
                                 "ts": 69.0}, ts=69.0))
        await orch.pump()
        assert execution.funding_payments == []
        bus.publish(new_message("survivor", TOPIC_APPROVED,
                                _approved(ts=70, qty=6.0), ts=70.0))
        await orch.pump()
        bus.publish(_snap(71, _book5(ts=71)))
        await orch.pump()
        assert execution.acct.pos is not None
        cash_after_fill = execution.acct.cash
        # Canned OKX-style funding rate 0.01% on ~$600 notional.
        bus.publish(new_message("radar", TOPIC_FUNDING,
                                {"symbol": "BTCUSDT", "rate": 0.0001,
                                 "ts": 72.0}, ts=72.0))
        await orch.pump()
        assert len(execution.funding_payments) == 1
        rec = execution.funding_payments[0]
        assert rec["status"] == "accrued"
        assert rec["payment"] == pytest.approx(0.06, abs=0.002)
        assert execution.acct.cash == pytest.approx(
            cash_after_fill - rec["payment"])
        # Missing rate: recorded honestly, charges 0.
        bus.publish(new_message("radar", TOPIC_FUNDING,
                                {"symbol": "BTCUSDT", "rate": None,
                                 "ts": 73.0}, ts=73.0))
        await orch.pump()
        assert len(execution.funding_payments) == 2
        assert execution.funding_payments[1]["status"] == "unavailable"
        assert execution.acct.cash == pytest.approx(
            cash_after_fill - rec["payment"])
    _run(drive())


# ------------------------------------------------------- agent: close fill price
def test_close_fill_price_is_exit_not_entry():
    bus, orch, execution, _ = _exec_orch()

    async def drive():
        bus.publish(new_message("survivor", TOPIC_APPROVED,
                                _approved(ts=70, qty=6.0), ts=70.0))
        await orch.pump()
        bus.publish(_snap(71, _book5(ts=71)))
        await orch.pump()
        entry = execution.acct.pos.entry
        # Price collapses through the stop (~entry - 25 bps).
        bus.publish(_snap(72, _book5(ts=72, mid=99.5)))
        await orch.pump()
    _run(drive())
    assert execution.acct.pos is None
    assert execution.acct.ledger and execution.acct.ledger[0]["reason"] == "stop"
    close = [f for f in execution.fills if f["kind"] == "close"][0]
    assert close["price"] == pytest.approx(execution.acct.ledger[0]["exit"])
    assert close["price"] != pytest.approx(execution.acct.ledger[0]["entry"])
    assert close["qty"] == pytest.approx(6.0)
    assert close["status"] == "FILLED"
    assert close["pnl"] < 0


# ------------------------------------------------------- veto coverage (new paths)
def test_veto_holds_for_limit_and_twap_forged_approvals():
    bus, orch, execution, _ = _exec_orch()
    veto_q = bus.subscribe(TOPIC_VETO, "probe")

    async def drive():
        for over in ({"order_type": "limit", "limit_price": 100.0},
                     {"execution": "twap", "twap_slices": 4}):
            payload = _approved(ts=70, qty=6.0, survivor_approved=False,
                                **over)
            bus.publish(new_message("attacker", TOPIC_APPROVED, payload,
                                    ts=70.0))
            await orch.pump()
        bus.publish(_snap(71, _book5(ts=71)))
        await orch.pump()
    _run(drive())
    assert execution.rejected_forgeries == 2
    assert execution.fills == [] and execution.acct.pos is None
    assert veto_q.qsize() == 0  # forgeries never reach SURVIVOR at all


# ------------------------------------------------------- end to end (SYNTHETIC)
def test_end_to_end_arbiter_survivor_execution_partial_fill():
    """ARBITER BUY -> SURVIVOR approve (6.0) -> EXECUTION partial fill on
    the thin tick-71 book (5.0) -> SURVIVOR + ARBITER notionals match the
    FILLED notional (5.0 x 100.025 = 500.125), not the requested 600."""
    bus = MessageBus()
    orch = Orchestrator(bus)
    agents = [RadarAgent(), FlowAgent(), LiquidityAgent(), HunterAgent(),
              EvaluatorAgent(), ArbiterAgent(), SurvivorAgent(),
              ExecutionAgent()]
    for a in agents:
        orch.register(a)
    arbiter = orch.by_name["arbiter"]
    survivor = orch.by_name["survivor"]
    execution = orch.by_name["execution"]
    approved_q = bus.subscribe(TOPIC_APPROVED, "probe")

    async def drive():
        await orch.start()
        for i in range(70):  # flat, balanced noise: no candidate
            await orch.step(_tick(i))
        bus.publish(new_message("predictor", TOPIC_CONSENSUS,
                                _consensus(ts=70, p_up=0.9), ts=70.0))
        await orch.pump()
        await orch.step(_tick(70, bid_q=9.0, ask_q=1.0))  # planted imbalance
        await orch.pump()
        # The approved order fills on the NEXT tick's book — made thin
        # here (5.0 ask depth) so the fill is partial by construction.
        await orch.step(_tick(71, ask_q=1.0))
        await orch.stop()
    _run(drive())
    assert arbiter.last_decision["action"] == "BUY"
    approval = approved_q.get_nowait().payload
    assert approval["survivor_approved"] is True
    assert approval["qty"] == pytest.approx(6.0)  # approved pre-fill
    assert execution.fills, "approved BUY never filled"
    fill = execution.fills[0]
    assert fill["kind"] == "open"
    assert fill["qty"] == pytest.approx(5.0)
    assert fill["requested_qty"] == pytest.approx(6.0)
    assert fill["status"] == "PARTIALLY_FILLED"
    assert fill["avg_price"] == pytest.approx(100.025)
    # SURVIVOR and ARBITER both track the filled notional (500.125).
    sv_pos = survivor.sv.positions["BTCUSDT"]
    assert sv_pos["qty"] == pytest.approx(5.0)
    assert sv_pos["notional"] == pytest.approx(500.125)
    arb_notional = arbiter._positions["BTCUSDT"][0]
    assert arb_notional == pytest.approx(500.125)
    assert execution.acct.pos.qty == pytest.approx(5.0)
