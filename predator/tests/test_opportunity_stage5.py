"""Stage 5 tests: opportunity discovery + evaluation (Part 5).

For EVERY detection type: a synthetic scenario with the event planted
(detector fires) and a noise/control scenario (detector stays silent).
Evaluation layer: MAE/MFE/time-to-target on known synthetic outcomes,
cost computation vs the execution model, risk/reward arithmetic,
probability calibration (stated vs observed frequency on synthetic
scenarios with known base rates), missing-input degradation, and
end-to-end: planted scenario -> RADAR -> HUNTER candidate -> evaluation
-> ARBITER decision (BUY on a strong planted edge, WAIT on noise),
with SURVIVOR still able to veto.

No real network anywhere. Cwd-independent (tmp_path + Path(__file__)
only) and proxy-proof (conftest sanitizer). All market results are
SYNTHETIC (deterministic generators, planted edges) and labeled as such.
"""
import asyncio
import math
import random

import pytest

from core.agents import (ArbiterAgent, EvaluatorAgent, ExecutionAgent,
                         FlowAgent, HunterAgent, LiquidityAgent, RadarAgent,
                         SurvivorAgent, build_system)
from core.agents.bus import MessageBus
from core.agents.detectors import DETECTION_TYPES, DetectorEngine
from core.agents.evaluation import (Evaluator, OutcomeStore,
                                    execution_cost_bps, reliability)
from core.agents.messages import (TOPIC_CONSENSUS, TOPIC_EVALUATED,
                                  TOPIC_LIQUIDITY, TOPIC_OPPORTUNITY,
                                  new_message)
from core.agents.orchestrator import Orchestrator
from core.config import Config
from core.types import Tick
from data.types import BookUpdate, Funding, Liquidation, MarkPrice, OpenInterest


def _run(coro):
    return asyncio.run(coro)


def _snap(ts, mid=100.0, buy=5.0, sell=5.0, bid_q=5.0, ask_q=5.0,
          perps=None, venues=None, spread_bps=1.0):
    bids = [(mid - 0.005 - i * 0.01, bid_q) for i in range(5)]
    asks = [(mid + 0.005 + i * 0.01, ask_q) for i in range(5)]
    return {"symbol": "BTCUSDT", "ts": ts, "mid": mid, "bids": bids,
            "asks": asks, "buy_vol": buy, "sell_vol": sell,
            "spread_bps": spread_bps, "perps": perps or {"available": []},
            "venues": venues or {}}


def _liq(ts, imb=0.0, bid=5.0, ask=5.0, replenishment=0.0,
         depth_delta=0.0, cancel_proxy=0.0, spread_bps=1.0):
    return {"symbol": "BTCUSDT", "ts": ts, "mid": 100.0,
            "bid_depth": bid, "ask_depth": ask, "imbalance": imb,
            "spread_bps": spread_bps, "top_bid_share": 0.2,
            "top_ask_share": 0.2, "depth_delta_proxy": depth_delta,
            "cancel_proxy": cancel_proxy, "replenishment": replenishment}


def _flow(ts, accel=0.0, ratio=0.0, flow_z=0.0, ofi=0.0):
    return {"symbol": "BTCUSDT", "ts": ts, "mid": 100.0, "net_flow": 0.0,
            "ofi": ofi, "hawkes_ratio": ratio, "acceleration": accel,
            "flow_z": flow_z, "buy_vol": 5.0, "sell_vol": 5.0}


def _baseline(engine, n=80, mid0=100.0):
    """Quiet deterministic baseline: small sinusoidal mids, balanced
    flow, balanced book. Returns all detections fired (expect: none)."""
    fired = []
    for i in range(n):
        mid = mid0 + 0.01 * math.sin(i * 0.7)
        fired += engine.on_snapshot(_snap(i, mid=mid))
    return fired


def _types(detections):
    return {d["detection_type"] for d in detections}


# ------------------------------------------------------- taxonomy inventory
def test_all_fourteen_detection_types_exist():
    assert len(DETECTION_TYPES) == 14
    assert set(DETECTION_TYPES) == {
        "liquidity_imbalance", "absorption", "aggressive_flow_acceleration",
        "liquidation_cascade", "unusual_oi_change", "funding_dislocation",
        "spot_perp_divergence", "cross_exchange_inefficiency",
        "volatility_transition", "order_book_anomaly",
        "statistical_deviation", "momentum_exhaustion",
        "short_term_dislocation", "emerging_regime_change"}
    engine = DetectorEngine()
    assert engine.status("BTCUSDT")["liquidation_cascade"]["available"] is False


# ------------------------------------------------------- 1. liquidity imbalance
def test_liquidity_imbalance_planted_and_noise():
    engine = DetectorEngine()
    assert _types(engine.on_snapshot(_snap(0, bid_q=9.0, ask_q=1.0))) \
        == {"liquidity_imbalance"}
    d = engine.on_snapshot(_snap(1, bid_q=9.0, ask_q=1.0))
    assert d == []  # cooldown: one candidate per persistent condition
    engine2 = DetectorEngine()
    assert engine2.on_snapshot(_snap(0, bid_q=5.0, ask_q=5.0)) == []
    assert engine2.on_liquidity(_liq(0, imb=0.1)) == []


# ------------------------------------------------------- 2. absorption
def test_absorption_planted_and_noise():
    engine = DetectorEngine()
    assert _baseline(engine, n=60) == []
    fired = []
    for i in range(60, 65):
        fired += engine.on_snapshot(_snap(i, mid=100.0, buy=50.0, sell=2.0))
        fired += engine.on_liquidity(_liq(i, replenishment=200.0))
    assert "absorption" in _types(fired)
    det = next(d for d in fired if d["detection_type"] == "absorption")
    assert det["direction_hint"] == "DOWN"  # aggressive buys absorbed
    # Noise: same heavy flow, but the price DOES move -> not absorption.
    engine2 = DetectorEngine()
    assert _baseline(engine2, n=60) == []
    fired2 = []
    for i in range(60, 65):
        fired2 += engine2.on_snapshot(
            _snap(i, mid=100.0 + 0.2 * (i - 59), buy=50.0, sell=2.0))
        fired2 += engine2.on_liquidity(_liq(i, replenishment=200.0))
    assert "absorption" not in _types(fired2)


# ------------------------------------------------------- 3. flow acceleration
def test_flow_acceleration_planted_and_noise():
    engine = DetectorEngine()
    assert _types(engine.on_flow(_flow(0, accel=0.9, flow_z=2.5))) \
        == {"aggressive_flow_acceleration"}
    assert engine.on_flow(_flow(1, accel=0.1, flow_z=0.2)) == []


# ------------------------------------------------------- 4. liquidation cascade
def test_liquidation_cascade_planted_and_noise():
    engine = DetectorEngine()
    # No liquidation source at all: unavailable, never fires.
    assert engine.status("BTCUSDT")["liquidation_cascade"]["available"] is False
    assert engine.on_snapshot(_snap(0, bid_q=9.0, ask_q=1.0)) != []  # imb only
    perps = {"available": ["liq"], "liq_flow": 3.0, "liq_notional": 50000.0}
    fired = engine.on_snapshot(_snap(10, perps=perps))
    assert "liquidation_cascade" in _types(fired)
    det = next(d for d in fired if d["detection_type"] == "liquidation_cascade")
    assert det["direction_hint"] == "UP"  # short liquidations = forced buying
    perps_down = {"available": ["liq"], "liq_flow": -3.0,
                  "liq_notional": -60000.0}
    engine2 = DetectorEngine()
    fired2 = engine2.on_snapshot(_snap(10, perps=perps_down))
    assert next(d for d in fired2
                if d["detection_type"] == "liquidation_cascade")["direction_hint"] == "DOWN"
    # Weak liquidation flow: silent.
    engine3 = DetectorEngine()
    weak = {"available": ["liq"], "liq_flow": 0.5, "liq_notional": 100.0}
    assert "liquidation_cascade" not in _types(engine3.on_snapshot(_snap(10, perps=weak)))


# ------------------------------------------------------- 5. unusual OI change
def test_unusual_oi_change_planted_and_noise():
    engine = DetectorEngine()
    assert engine.status("BTCUSDT")["unusual_oi_change"]["available"] is False
    perps = {"available": ["oi"], "oi_chg": 3.2}
    fired = engine.on_snapshot(_snap(0, perps=perps))
    assert "unusual_oi_change" in _types(fired)
    engine2 = DetectorEngine()
    weak = {"available": ["oi"], "oi_chg": 0.4}
    assert "unusual_oi_change" not in _types(engine2.on_snapshot(_snap(0, perps=weak)))


# ------------------------------------------------------- 6. funding dislocation
def test_funding_dislocation_planted_and_noise():
    engine = DetectorEngine()
    assert engine.status("BTCUSDT")["funding_dislocation"]["available"] is False
    perps = {"available": ["funding"], "funding_z": 3.0, "funding": 0.001}
    fired = engine.on_snapshot(_snap(0, perps=perps))
    det = next(d for d in fired if d["detection_type"] == "funding_dislocation")
    assert det["direction_hint"] == "DOWN"  # crowded longs revert
    engine2 = DetectorEngine()
    perps2 = {"available": ["funding"], "funding_z": -3.0, "funding": -0.001}
    det2 = next(d for d in engine2.on_snapshot(_snap(0, perps=perps2))
                if d["detection_type"] == "funding_dislocation")
    assert det2["direction_hint"] == "UP"
    engine3 = DetectorEngine()
    weak = {"available": ["funding"], "funding_z": 0.5}
    assert "funding_dislocation" not in _types(engine3.on_snapshot(_snap(0, perps=weak)))


# ------------------------------------------------------- 7. spot/perp divergence
def test_spot_perp_divergence_planted_and_noise():
    engine = DetectorEngine()
    assert engine.status("BTCUSDT")["spot_perp_divergence"]["available"] is False
    perps = {"available": ["mark"], "divergence": 3.0, "divergence_bps": 12.0}
    fired = engine.on_snapshot(_snap(0, perps=perps))
    assert next(d for d in fired
                if d["detection_type"] == "spot_perp_divergence")["direction_hint"] == "UP"
    engine2 = DetectorEngine()
    # Wide raw divergence in bps fires even with a small z.
    perps2 = {"available": ["mark"], "divergence": 0.5, "divergence_bps": -25.0}
    assert next(d for d in engine2.on_snapshot(_snap(0, perps=perps2))
                if d["detection_type"] == "spot_perp_divergence")["direction_hint"] == "DOWN"
    engine3 = DetectorEngine()
    weak = {"available": ["mark"], "divergence": 0.5, "divergence_bps": 2.0}
    assert "spot_perp_divergence" not in _types(engine3.on_snapshot(_snap(0, perps=weak)))


# ------------------------------------------------------- 8. cross-exchange
def test_cross_exchange_planted_and_noise():
    engine = DetectorEngine()
    assert engine.status("BTCUSDT")["cross_exchange_inefficiency"]["available"] is False
    fired = engine.on_snapshot(_snap(0, mid=100.0,
                                     venues={"okx": 100.0, "bybit": 100.15}))
    det = next(d for d in fired
               if d["detection_type"] == "cross_exchange_inefficiency")
    assert det["direction_hint"] == "UP"  # local venue is the cheapest
    assert det["features"]["venue_spread_bps"] == pytest.approx(15.0, abs=0.5)
    engine2 = DetectorEngine()
    assert "cross_exchange_inefficiency" not in _types(
        engine2.on_snapshot(_snap(0, venues={"okx": 100.0, "bybit": 100.02})))
    engine3 = DetectorEngine()
    assert "cross_exchange_inefficiency" not in _types(
        engine3.on_snapshot(_snap(0, venues={"okx": 100.0})))
    assert engine3.status("BTCUSDT")["cross_exchange_inefficiency"]["available"] is False


# ------------------------------------------------------- 9. volatility transition
def test_volatility_transition_planted_and_noise():
    engine = DetectorEngine()
    assert _baseline(engine, n=80) == []
    assert "volatility_transition" not in _types(_baseline(engine, n=40))
    # Volatile window: returns alternate +-0.3% (30x the quiet ~0.01%).
    fired = []
    mid = 100.0
    for i in range(120, 140):
        mid *= 1.003 if i % 2 == 0 else 0.997
        fired += engine.on_snapshot(_snap(i, mid=mid))
    assert "volatility_transition" in _types(fired)


# ------------------------------------------------------- 10. order-book anomaly
def test_order_book_anomaly_planted_and_noise():
    # Spread leg: 20 bps vs a 1 bp median.
    engine = DetectorEngine()
    assert _baseline(engine, n=20, mid0=100.0) == []
    fired = engine.on_snapshot(_snap(20, spread_bps=20.0))
    assert "order_book_anomaly" in _types(fired)
    assert "spread" in next(d for d in fired
                             if d["detection_type"] == "order_book_anomaly")["features"]["legs"]
    # Top-share leg: one level holds 80% of its side.
    engine2 = DetectorEngine()
    bids = [(99.99, 8.0)] + [(99.98 - i * 0.01, 0.5) for i in range(4)]
    asks = [(100.01 + i * 0.01, 2.0) for i in range(5)]
    snap = _snap(0)
    snap["bids"], snap["asks"] = bids, asks
    fired2 = engine2.on_snapshot(snap)
    assert "order_book_anomaly" in _types(fired2)
    # Cancel-proxy leg: depth vanished with no trade behind it. (PROXY:
    # true per-order cancels are not observable from L2 book updates.)
    engine3 = DetectorEngine()
    fired3 = engine3.on_liquidity(_liq(0, bid=5.0, ask=5.0, cancel_proxy=30.0))
    assert "order_book_anomaly" in _types(fired3)
    # Noise: normal spread, diffuse book, no cancels.
    engine4 = DetectorEngine()
    assert _baseline(engine4, n=20) == []
    assert engine4.on_liquidity(_liq(20)) == []


# ------------------------------------------------------- 11. statistical deviation
def test_statistical_deviation_planted_and_noise():
    engine = DetectorEngine()
    assert _baseline(engine, n=60) == []
    fired = engine.on_snapshot(_snap(60, mid=101.0))
    det = next(d for d in fired if d["detection_type"] == "statistical_deviation")
    assert det["direction_hint"] == "DOWN"  # reversion
    assert det["features"]["z"] > 3.0
    engine2 = DetectorEngine()
    assert "statistical_deviation" not in _types(_baseline(engine2, n=80))


# ------------------------------------------------------- 12. momentum exhaustion
def test_momentum_exhaustion_planted_and_noise():
    engine = DetectorEngine()
    assert _baseline(engine, n=60) == []
    mid = 100.0
    for i in range(60, 80):  # 20 ticks of +0.15% on heavy buying
        mid *= 1.0015
        engine.on_snapshot(_snap(i, mid=mid, buy=30.0, sell=2.0))
    # Reversal tick: heavy selling, book flipped to ask-heavy.
    fired = engine.on_snapshot(_snap(80, mid=mid, buy=2.0, sell=30.0,
                                     bid_q=1.0, ask_q=9.0))
    fired += engine.on_liquidity(_liq(80, imb=-0.8, bid=5.0, ask=45.0))
    assert "momentum_exhaustion" in _types(fired)
    det = next(d for d in fired if d["detection_type"] == "momentum_exhaustion")
    assert det["direction_hint"] == "DOWN"
    assert det["features"]["ret_20_bps"] == pytest.approx(285.0, abs=5.0)
    # Noise: the same 20-tick rise with NO flow reversal -> silent.
    engine2 = DetectorEngine()
    assert _baseline(engine2, n=60) == []
    mid = 100.0
    fired2 = []
    for i in range(60, 81):
        mid *= 1.0015
        fired2 += engine2.on_snapshot(_snap(i, mid=mid, buy=30.0, sell=2.0))
    assert "momentum_exhaustion" not in _types(fired2)


# ------------------------------------------------------- 13. short-term dislocation
def test_short_term_dislocation_planted_and_noise():
    engine = DetectorEngine()
    assert _baseline(engine, n=60) == []
    fired = engine.on_snapshot(_snap(60, mid=100.5))  # +0.5% jump, no flow
    det = next(d for d in fired if d["detection_type"] == "short_term_dislocation")
    assert det["direction_hint"] == "DOWN"  # fade the unsupported jump
    # Same jump WITH heavy buy flow: supported, not a dislocation.
    engine2 = DetectorEngine()
    assert _baseline(engine2, n=60) == []
    assert "short_term_dislocation" not in _types(
        engine2.on_snapshot(_snap(60, mid=100.5, buy=50.0, sell=2.0)))


# ------------------------------------------------------- 14. emerging regime change
def test_emerging_regime_change_planted_and_noise():
    engine = DetectorEngine()
    assert engine.status("BTCUSDT")["emerging_regime_change"]["available"] is False
    assert engine.on_regime({"symbol": "BTCUSDT", "ts": 0,
                             "regime": ["QUIET", 0.8]}) == []  # first: no prev
    fired = engine.on_regime({"symbol": "BTCUSDT", "ts": 1,
                              "regime": ["ACTIVE", 0.8]})
    assert "emerging_regime_change" in _types(fired)
    assert engine.status("BTCUSDT")["emerging_regime_change"]["available"] is True
    assert engine.on_regime({"symbol": "BTCUSDT", "ts": 2,
                             "regime": ["ACTIVE", 0.8]}) == []  # no change
    # Low-confidence change does not fire.
    engine2 = DetectorEngine()
    engine2.on_regime({"symbol": "BTCUSDT", "ts": 0, "regime": ["QUIET", 0.8]})
    assert engine2.on_regime({"symbol": "BTCUSDT", "ts": 1,
                              "regime": ["STRESSED", 0.4]}) == []


# ------------------------------------------------------- availability / degradation
def test_missing_input_degradation_system_keeps_running(tmp_path):
    """OI source down (no OI event ever seen): OI detectors report
    unavailable with the reason, the rest of the system keeps running."""
    orch = build_system(memory_db=str(tmp_path / "memory.db"),
                        warmup_labels=10 ** 9, horizons=["very_short"])
    hunter = orch.by_name["hunter"]
    assert hunter.detector_status()["unusual_oi_change"]["available"] is False

    async def drive():
        await orch.start()
        for i in range(30):
            t = Tick(i, tuple((100.0 - 0.005 - j * 0.01, 5.0) for j in range(5)),
                     tuple((100.0 + 0.005 + j * 0.01, 5.0) for j in range(5)),
                     5.0, 5.0)
            await orch.step(t)
        await orch.stop()
    _run(drive())
    assert hunter.detector_status()["unusual_oi_change"]["available"] is False
    assert "OKX" in hunter.detector_status()["unusual_oi_change"]["reason"]
    assert all(v["errors"] == 0 for v in orch.health()["agents"].values())
    # The evaluator still evaluates candidates without a consensus:
    # p is None (not invented), the system does not crash.
    ev = orch.by_name["evaluator"]
    assert ev.evaluator.outcomes.n_resolved() == 0


def test_radar_carries_perps_and_venues_to_snapshots():
    bus = MessageBus()
    radar = RadarAgent()
    radar.attach(bus)
    snaps = bus.subscribe("market.snapshot", "probe")
    radar.ingest_event(Funding(exchange="okx", symbol="BTCUSDT", ts=1.0,
                               ingest_ts=1.0, rate=0.0001))
    radar.ingest_event(OpenInterest(exchange="okx", symbol="BTCUSDT", ts=2.0,
                                    ingest_ts=2.0, oi=100000.0))
    radar.ingest_event(Liquidation(exchange="okx", symbol="BTCUSDT", ts=5.0,
                                   ingest_ts=5.0, side="long", price=100.0,
                                   qty=10.0))
    radar.ingest_event(MarkPrice(exchange="okx", symbol="BTCUSDT", ts=4.0,
                                 ingest_ts=4.0, mark=100.05))
    radar.ingest_event(BookUpdate(exchange="okx", symbol="BTCUSDT", ts=5.0,
                                  ingest_ts=5.0, bids=[(99.99, 5.0)],
                                  asks=[(100.01, 5.0)], is_snapshot=True))
    radar.ingest_event(BookUpdate(exchange="bybit", symbol="BTCUSDT", ts=6.0,
                                  ingest_ts=6.0, bids=[(100.0, 5.0)],
                                  asks=[(100.02, 5.0)], is_snapshot=True))
    # Two snapshots were emitted (one per book). The ts=5 snapshot
    # carries the liquidation notional of that same second (long liq
    # = forced selling, -10 x 100 = -1000); the ts=6 snapshot carries
    # both venues and the full perps summary.
    first = snaps.get_nowait().payload
    assert first["perps"]["liq_notional"] == pytest.approx(-1000.0)
    snap = first
    while not snaps.empty():
        snap = snaps.get_nowait().payload
    assert set(snap["perps"]["available"]) == {"funding", "oi", "liq", "mark"}
    assert set(snap["venues"]) == {"okx", "bybit"}
    assert radar.perps.stats()["available"]["BTCUSDT"] == 4


def test_liquidity_cancel_proxy_is_labelled_a_proxy():
    bus = MessageBus()
    orch = Orchestrator(bus)
    liq = LiquidityAgent()
    orch.register(liq)

    async def drive():
        bus.publish(new_message("radar", "market.snapshot", {
            "symbol": "BTCUSDT", "ts": 0, "mid": 100.0,
            "bids": [[99.0, 10.0]] * 5, "asks": [[101.0, 10.0]] * 5,
            "buy_vol": 0.0, "sell_vol": 0.0, "spread_bps": 1.0}, ts=0.0))
        await orch.pump()
        bus.publish(new_message("radar", "market.snapshot", {
            "symbol": "BTCUSDT", "ts": 1, "mid": 100.0,
            "bids": [[99.0, 2.0]] * 5, "asks": [[101.0, 2.0]] * 5,
            "buy_vol": 0.0, "sell_vol": 0.0, "spread_bps": 1.0}, ts=1.0))
        await orch.pump()
    _run(drive())
    st = liq.last_state["BTCUSDT"]
    # Depth fell 100 -> 20 with zero trades: -80 net, all of it proxy cancels.
    assert st["depth_delta_proxy"] == pytest.approx(-80.0)
    assert st["cancel_proxy"] == pytest.approx(80.0)


# ------------------------------------------------------- evaluation layer
def _consensus(ts=0, p_up=0.9, tradeable=True):
    return {"symbol": "BTCUSDT", "ts": ts, "tradeable": tradeable,
            "direction": "UP" if p_up > 0.55 else "FLAT", "p_up": p_up,
            "p_down": round(1 - p_up, 3), "chosen_horizon": "very_short",
            "confidence_interval": [0.8, 0.98], "expected_move_bps": 12.0,
            "uncertainty": 0.09, "model_disagreement": 0.05,
            "regime": ["ACTIVE", 0.7],
            "all_horizons": {"very_short": p_up, "short": 0.85},
            "reason": "" if tradeable else "no live head"}


def _candidate(ts=0, dtype="liquidity_imbalance", hint="UP", score=0.8):
    return {"symbol": "BTCUSDT", "ts": ts, "detection_type": dtype,
            "raw_score": score, "direction_hint": hint, "features": {}}


def _book(mid=100.0):
    return {"mid": mid,
            "bids": [(99.99, 1.0), (99.98, 5.0)],
            "asks": [(100.01, 1.0), (100.02, 5.0)]}


def test_execution_cost_vs_walk_book():
    # Entry walks the ask: 0.5 @ 100.01 vs mid 100.00 -> 1 bp one way.
    # Round trip: fees 2 x 0.04% = 8 bps + 2 x 1 bp slippage = 10 bps.
    cost, detail = execution_cost_bps(_book()["asks"], 1, 0.5, 0.0004, 1.0, 100.0)
    assert cost == pytest.approx(10.0)
    assert detail["book"] == "walked" and detail["fill_px"] == pytest.approx(100.01)
    # No book: honest fallback (fees + spread), flagged as such.
    cost2, detail2 = execution_cost_bps(None, 1, 0.5, 0.0004, 2.0, 100.0)
    assert cost2 == pytest.approx(10.0)
    assert "missing" in detail2["book"]


def test_evaluate_strong_candidate_arithmetic():
    ev = Evaluator(cfg=Config())
    out = ev.evaluate(_candidate(), consensus=_consensus(),
                      liquidity={"spread_bps": 1.0, "mid": 100.0},
                      book=_book(), memory={"base_rate": 0.8, "n_neighbours": 20},
                      monitor={"heads": {"very_short": {"monitor": {"trusted": True}}}})
    assert out["p_direction"] == pytest.approx(0.9)  # calibrated consensus, NOT raw score
    assert out["p_direction"] != 0.8  # the raw detection score is not the probability
    # Expected return: 0.9*40 - 0.1*25 - 10.0 cost = 23.5 bps.
    assert out["cost_bps"] == pytest.approx(10.0)
    assert out["expected_return_bps"] == pytest.approx(23.5)
    assert out["risk_reward"] == pytest.approx(1.6)
    assert out["uncertainty"]["disagreement_across_horizons"] == pytest.approx(0.05)
    assert out["uncertainty"]["chosen_head_trusted"] is True
    assert out["evaluable"] is True
    # No outcomes exist yet: excursions are insufficient-history, not invented.
    assert out["history"]["insufficient_history"] is True
    assert out["expected_mae_bps"] is None and out["expected_mfe_bps"] is None
    assert out["expected_time_to_target_ticks"] is None
    assert out["invalidation_probability"] is None


def test_evaluate_down_candidate_and_no_consensus():
    ev = Evaluator(cfg=Config())
    out = ev.evaluate(_candidate(hint="DOWN"), consensus=_consensus(),
                      liquidity={"spread_bps": 1.0}, book=_book())
    assert out["p_direction"] == pytest.approx(0.1)  # 1 - p_up
    out2 = ev.evaluate(_candidate(), consensus=None, book=_book())
    assert out2["p_direction"] is None and out2["evaluable"] is False
    assert out2["expected_return_bps"] is None
    assert "no consensus" in out2["p_reason"]
    out3 = ev.evaluate(_candidate(), consensus=_consensus(tradeable=False),
                       book=_book())
    assert out3["p_direction"] is None
    assert "not tradeable" in out3["p_reason"]


def test_outcome_store_mae_mfe_time_to_target():
    store = OutcomeStore(horizon_ticks=30, tp_bps=40.0, sl_bps=25.0)
    store.record("c1", "BTCUSDT", 0, 100.0, "UP", 0.9)
    assert store.update("BTCUSDT", 5, 100.30) == []   # MFE +30 bps
    assert store.update("BTCUSDT", 10, 99.80) == []   # MAE -20 bps
    done = store.update("BTCUSDT", 30, 100.10)        # matures at horizon
    assert len(done) == 1
    rec = done[0]
    assert rec["mfe_bps"] == pytest.approx(30.0)
    assert rec["mae_bps"] == pytest.approx(-20.0)
    assert rec["time_to_target"] is None  # 40 bps target never hit
    assert rec["invalidated"] is False
    assert rec["y_direction"] == 1  # ended up in the predicted direction
    # Target hit: resolved early with an exact time-to-target.
    store2 = OutcomeStore(horizon_ticks=30, tp_bps=40.0, sl_bps=25.0)
    store2.record("c2", "BTCUSDT", 0, 100.0, "UP", 0.9)
    done2 = store2.update("BTCUSDT", 12, 100.45)
    assert done2[0]["time_to_target"] == 12
    assert done2[0]["mfe_bps"] == pytest.approx(45.0)
    # Invalidation: stop hit resolves immediately.
    store3 = OutcomeStore(horizon_ticks=30, tp_bps=40.0, sl_bps=25.0)
    store3.record("c3", "BTCUSDT", 0, 100.0, "UP", 0.9)
    done3 = store3.update("BTCUSDT", 3, 99.70)
    assert done3[0]["invalidated"] is True and done3[0]["y_direction"] == 0


def test_outcome_summary_only_after_enough_history():
    store = OutcomeStore(horizon_ticks=30)
    assert store.summary()["insufficient_history"] is True
    for i in range(20):
        store.record(f"c{i}", "BTCUSDT", 0, 100.0, "UP", 0.9)
    store.update("BTCUSDT", 5, 100.20)
    store.update("BTCUSDT", 10, 99.90)
    store.update("BTCUSDT", 30, 100.05)
    s = store.summary()
    assert s["insufficient_history"] is False and s["n_resolved"] == 20
    assert s["mae_bps"] == pytest.approx(10.0)
    assert s["mfe_bps"] == pytest.approx(20.0)
    assert s["invalidation_rate"] == pytest.approx(0.0)
    assert s["mean_time_to_target"] is None and s["n_target_hit"] == 0


def test_probability_calibration_on_known_base_rates():
    """SYNTHETIC calibration curve: stated p in {0.6,0.7,0.8,0.9} with
    outcomes drawn at exactly those base rates — the stated frequency
    must track the observed frequency bucket by bucket."""
    rng = random.Random(11)
    pairs = []
    for p in (0.6, 0.7, 0.8, 0.9):
        for _ in range(500):
            pairs.append((p, 1 if rng.random() < p else 0))
    rep = reliability(pairs)
    assert rep["n"] == 2000
    assert rep["max_deviation"] < 0.12, rep["buckets"]
    assert rep["brier_skill"] > 0.03
    # The same pairs through the evaluator's Platt path: the recalibrated
    # probability stays near the (already calibrated) stated value.
    ev = Evaluator(cfg=Config())
    for p, y in pairs:
        ev.record_outcome(p, y)
    assert abs(ev.platt.apply(0.7) - 0.7) < 0.15
    report = ev.calibration_report()
    assert report["max_deviation"] < 0.12
    assert report["n"] == 2000


# ------------------------------------------------------- end to end
def _e2e_orch(tmp_path):
    """Minimal pipeline for the Stage 5 path: RADAR -> FLOW/LIQUIDITY ->
    HUNTER -> EVALUATOR -> ARBITER -> SURVIVOR -> EXECUTION (consensus
    is injected, as in the Stage 4 chain tests, so the QUANT warm-up
    does not gate the Stage 5 assertions)."""
    bus = MessageBus()
    orch = Orchestrator(bus)
    agents = [RadarAgent(), FlowAgent(), LiquidityAgent(), HunterAgent(),
              EvaluatorAgent(), ArbiterAgent(), SurvivorAgent(),
              ExecutionAgent()]
    for a in agents:
        orch.register(a)
    return bus, orch


def _tick(ts, mid=100.0, buy=5.0, sell=5.0, bid_q=5.0, ask_q=5.0):
    bids = tuple((mid - 0.005 - i * 0.01, bid_q) for i in range(5))
    asks = tuple((mid + 0.005 + i * 0.01, ask_q) for i in range(5))
    return Tick(ts, bids, asks, buy, sell)


def test_end_to_end_planted_edge_buys(tmp_path):
    bus, orch = _e2e_orch(tmp_path)
    hunter = orch.by_name["hunter"]
    evaluator = orch.by_name["evaluator"]
    arbiter = orch.by_name["arbiter"]
    execution = orch.by_name["execution"]
    evaluated_q = bus.subscribe(TOPIC_EVALUATED, "probe")

    async def drive():
        await orch.start()
        for i in range(70):  # flat, balanced noise: no candidate
            await orch.step(_tick(i))
        assert hunter.candidates == []
        # A strong tradeable consensus for ts=70, BEFORE the plant:
        # the evaluator will use it (calibrated p), the arbiter will
        # re-decide on the evaluation.
        bus.publish(new_message("predictor", TOPIC_CONSENSUS,
                                _consensus(ts=70, p_up=0.9), ts=70.0))
        await orch.pump()
        # Plant: one-sided book at ts=70 -> liquidity_imbalance UP.
        await orch.step(_tick(70, bid_q=9.0, ask_q=1.0))
        await orch.pump()
        # The approved order fills on the NEXT tick's book (latency).
        await orch.step(_tick(71))
        await orch.stop()
    _run(drive())
    assert any(c["detection_type"] == "liquidity_imbalance"
               for c in hunter.candidates)
    assert evaluated_q.qsize() >= 1
    ev = evaluated_q.get_nowait().payload
    assert ev["detection_type"] == "liquidity_imbalance"
    assert ev["p_direction"] == pytest.approx(0.9)
    assert ev["expected_return_bps"] > 0
    assert ev["history"]["insufficient_history"] is True  # honest: no outcomes yet
    assert arbiter.last_decision["action"] == "BUY"
    assert any("evaluation" in r for r in arbiter.last_decision["reasons"])
    assert execution.fills, "approved BUY never filled"
    assert execution.fills[0]["kind"] == "open"


def test_end_to_end_noise_waits(tmp_path):
    bus, orch = _e2e_orch(tmp_path)
    hunter = orch.by_name["hunter"]
    arbiter = orch.by_name["arbiter"]

    async def drive():
        await orch.start()
        for i in range(70):  # flat, balanced noise
            await orch.step(_tick(i))
        bus.publish(new_message("predictor", TOPIC_CONSENSUS,
                                _consensus(ts=70, p_up=0.52), ts=70.0))
        await orch.pump()
        await orch.stop()
    _run(drive())
    assert hunter.candidates == []
    assert arbiter.last_decision["action"] == "WAIT"
    assert orch.by_name["execution"].fills == []


def test_end_to_end_survivor_still_vetoes(tmp_path):
    """Same planted edge, but SURVIVOR is halted (max drawdown): the
    BUY is vetoed, no order is approved, no fill exists."""
    bus, orch = _e2e_orch(tmp_path)
    survivor = orch.by_name["survivor"]
    arbiter = orch.by_name["arbiter"]
    execution = orch.by_name["execution"]
    veto_q = bus.subscribe("order.veto", "probe")
    approved_q = bus.subscribe("order.approved", "probe")
    survivor.update_equity(800.0)  # peak 1000 -> >10% drawdown, latched halt
    assert survivor.sv.check(800.0, 1000.0) is False
    assert survivor.sv.halted

    async def drive():
        await orch.start()
        for i in range(70):
            await orch.step(_tick(i))
        bus.publish(new_message("predictor", TOPIC_CONSENSUS,
                                _consensus(ts=70, p_up=0.9), ts=70.0))
        await orch.pump()
        await orch.step(_tick(70, bid_q=9.0, ask_q=1.0))
        await orch.pump()
        await orch.step(_tick(71))
        await orch.stop()
    _run(drive())
    assert arbiter.last_decision["action"] == "BUY"
    assert veto_q.qsize() >= 1
    assert approved_q.qsize() == 0
    assert execution.fills == [] and execution.acct.pos is None
