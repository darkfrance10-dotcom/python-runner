"""Stage 4 tests: multi-agent architecture (Part 4).

Message schema, agent interface conformance, orchestrator concurrency
(one slow agent never blocks others — timing-asserted), SURVIVOR veto
cannot be bypassed (ARBITER BUY + SURVIVOR halt => no order, and no code
path skips the check), risk-state persistence across restart (audit F-02),
MACRO no-op honesty (no fabricated events), MEMORY store/retrieve
round-trip + base-rate correctness on synthetic data, end-to-end tick:
RADAR snapshot -> FLOW/LIQUIDITY -> QUANT/PREDICTOR -> HUNTER -> ARBITER
-> SURVIVOR -> EXECUTION on synthetic ticks.

No real network anywhere. Cwd-independent (tmp_path + Path(__file__) only)
and proxy-proof (conftest sanitizer). All market results are SYNTHETIC
(deterministic generators, planted edges) and labeled as such.
"""
import asyncio
import json
import time

import pytest

from core.agents import (ArbiterAgent, ExecutionAgent, FlowAgent,
                         HunterAgent, LiquidityAgent, MacroAgent,
                         MemoryAgent, PredictorAgent, QuantAgent, RadarAgent,
                         SurvivorAgent, build_system)
from core.agents.base import Agent
from core.agents.bus import MessageBus
from core.agents.macro import FileMacroProvider, NoOpMacroProvider
from core.agents.memory import MemoryStore
from core.agents.messages import (TOPIC_APPROVED, TOPIC_CONSENSUS,
                                  TOPIC_DECISION, TOPIC_FLOW,
                                  TOPIC_FORECAST, TOPIC_LIQUIDITY, TOPIC_MACRO,
                                  TOPIC_SNAPSHOT, TOPIC_VETO, AgentMessage,
                                  new_message)
from core.agents.orchestrator import Orchestrator
from core.config import Config
from core.replay import synthetic
from core.types import Tick
from data.state_store import StateStore
from data.types import BookUpdate


def _run(coro):
    return asyncio.run(coro)


def _tick(ts, mid=100.0, buy=6.0, sell=4.0, bid_q=5.0, ask_q=5.0):
    bids = tuple((mid - 0.005 - i * 0.01, bid_q) for i in range(5))
    asks = tuple((mid + 0.005 + i * 0.01, ask_q) for i in range(5))
    return Tick(ts, bids, asks, buy, sell)


def _snapshot_msg(symbol="BTCUSDT", ts=0, mid=100.0, buy=6.0, sell=4.0,
                  bid_q=5.0, ask_q=5.0):
    t = _tick(ts, mid, buy, sell, bid_q, ask_q)
    return new_message("radar", TOPIC_SNAPSHOT, {
        "symbol": symbol, "ts": t.ts, "mid": t.mid,
        "bids": [list(l) for l in t.bids], "asks": [list(l) for l in t.asks],
        "buy_vol": t.buy_vol, "sell_vol": t.sell_vol, "spread_bps": 1.0,
        "feed": {"symbol": symbol, "data_ok": True, "staleness_s": 0.0,
                 "n_events": 1, "gaps": 0}}, ts=float(ts))


def _forecast(horizon="very_short", ts=0, p_up=0.9, status="live"):
    return {"horizon": horizon, "horizon_ticks": 30, "ts": ts,
            "symbol": "BTCUSDT",
            "direction": "UP" if p_up > 0.55 else "DOWN" if p_up < 0.45 else "FLAT",
            "p_up": p_up, "p_down": round(1 - p_up, 3),
            "confidence_interval": [0.8, 0.98], "expected_move_bps": 12.0,
            "typical_move_bps": 10.0, "uncertainty": 0.09,
            "model_disagreement": 0.05,
            "invalidating_conditions": ["regime switches to STRESSED"],
            "supporting_evidence": [{"feature": "flow", "weight": 1.0,
                                     "contribution": 0.5}],
            "regime": ["ACTIVE", 0.7], "status": status,
            "warmed_up": status == "live", "n_learned": 600}


# ------------------------------------------------------- message schema
def test_message_schema_validation():
    with pytest.raises(ValueError):
        AgentMessage(sender="x", topic="no.such.topic", payload={})
    with pytest.raises(ValueError):
        AgentMessage(sender="", topic=TOPIC_SNAPSHOT, payload={})
    with pytest.raises(ValueError):
        AgentMessage(sender="x", topic=TOPIC_SNAPSHOT, payload=[1, 2])
    with pytest.raises(ValueError):
        AgentMessage(sender="x", topic=TOPIC_SNAPSHOT, payload={}, ts=-1)
    m = new_message("radar", TOPIC_SNAPSHOT, {"a": 1}, ts=42.0)
    assert m.correlation_id  # auto correlation id
    with pytest.raises(Exception):
        m.sender = "forged"  # frozen: messages in flight cannot be mutated
    derived = m.with_payload(b=2)
    assert derived.payload == {"a": 1, "b": 2}
    assert derived.correlation_id == m.correlation_id
    assert derived.message_id != m.message_id


def test_bus_backpressure_drops_are_counted_not_blocking():
    bus = MessageBus(maxsize=1)
    bus.subscribe(TOPIC_SNAPSHOT, "consumer")
    assert bus.publish(_snapshot_msg(ts=0)) == 1
    assert bus.publish(_snapshot_msg(ts=1)) == 0  # queue full: dropped
    assert bus.publish(_snapshot_msg(ts=2)) == 0
    assert bus.published == 3 and bus.dropped == 2


# ------------------------------------------------------- interface conformance
def test_agent_interface_conformance_all_eleven(tmp_path):
    # Stage 5: the system now has 12 agents — EVALUATOR (Part 5
    # evaluation layer) joined between HUNTER and ARBITER. The name
    # "all_eleven" is kept for the Stage 4 test's identity; the count
    # below is the Stage 5 inventory.
    orch = build_system(memory_db=str(tmp_path / "memory.db"))
    assert len(orch.agents) == 12
    names = {a.name for a in orch.agents}
    assert names == {"radar", "hunter", "evaluator", "flow", "liquidity", "quant",
                     "macro", "memory", "predictor", "execution",
                     "arbiter", "survivor"}
    for agent in orch.agents:
        assert isinstance(agent, Agent)
        assert callable(agent.on_message) and callable(agent.tick)
        h = agent.health()
        assert h["name"] == agent.name and h["status"] == "ok"
        assert isinstance(agent.topics, tuple)


# ------------------------------------------------------- orchestrator concurrency
class _SlowAgent(Agent):
    name = "slow"
    topics = (TOPIC_SNAPSHOT,)

    async def on_message(self, msg):
        await asyncio.sleep(2.0)


class _FastAgent(Agent):
    name = "fast"
    topics = (TOPIC_SNAPSHOT,)
    seen: list = []

    async def on_message(self, msg):
        self.seen.append(msg.ts)


def test_orchestrator_slow_agent_does_not_block_others():
    bus = MessageBus()
    orch = Orchestrator(bus)
    slow = _SlowAgent(bus=None, timeout_s=0.1)
    fast = _FastAgent(bus=None, timeout_s=5.0)
    orch.register(slow)
    orch.register(fast)
    bus.publish(_snapshot_msg(ts=7))
    t0 = time.perf_counter()
    _run(orch.pump())
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.5, f"slow agent blocked the loop for {elapsed:.2f}s"
    assert fast.seen == [7.0]
    assert slow.errors >= 1  # timeout counted against the slow agent only


# ------------------------------------------------------- SURVIVOR veto
def test_survivor_veto_cannot_be_bypassed(tmp_path):
    """ARBITER BUY + SURVIVOR halted => no order.approved, a veto is
    emitted, EXECUTION holds no fill — and there is no code path that
    skips the check: EXECUTION subscribes only to order.approved, never
    to decision (proven by publishing a decision straight at it)."""
    bus = MessageBus()
    orch = Orchestrator(bus)
    arbiter = ArbiterAgent()
    survivor = SurvivorAgent()
    execution = ExecutionAgent()
    for a in (arbiter, survivor, execution):
        orch.register(a)
    approved_q = bus.subscribe(TOPIC_APPROVED, "test-probe")
    veto_q = bus.subscribe(TOPIC_VETO, "test-probe")
    # Trip the latched max-drawdown halt: equity 800 vs peak 1000 (> 10%).
    survivor.update_equity(800.0)
    assert survivor.sv.check(800.0, 1000.0) is False
    assert survivor.sv.halted and survivor.sv.reason == "max drawdown"

    async def drive():
        # Liquidity first (arbiter needs mid + spread for the edge math).
        bus.publish(new_message("liquidity", TOPIC_LIQUIDITY,
                                {"symbol": "BTCUSDT", "ts": 0, "mid": 100.0,
                                 "bid_depth": 5.0, "ask_depth": 5.0,
                                 "imbalance": 0.0, "spread_bps": 1.0,
                                 "top_bid_share": 0.2, "top_ask_share": 0.2,
                                 "depth_delta_proxy": 0.0, "replenishment": 0.0},
                                ts=0.0))
        await orch.pump()
        # A strong tradeable consensus: ARBITER will decide BUY.
        bus.publish(new_message("predictor", TOPIC_CONSENSUS, {
            "symbol": "BTCUSDT", "ts": 0, "tradeable": True, "direction": "UP",
            "p_up": 0.9, "p_down": 0.1, "chosen_horizon": "very_short",
            "confidence_interval": [0.8, 0.98], "expected_move_bps": 12.0,
            "uncertainty": 0.09, "model_disagreement": 0.05,
            "regime": ["ACTIVE", 0.7], "all_horizons": {"very_short": 0.9},
            "reason": ""}, ts=0.0))
        await orch.pump()
        # A decision published straight at EXECUTION (bypass attempt).
        bus.publish(new_message("arbiter", TOPIC_DECISION, {
            "symbol": "BTCUSDT", "ts": 1, "action": "BUY", "side": 1,
            "p_up": 0.9, "edge_bps": 20.0, "reasons": ["bypass attempt"],
            "chosen_horizon": "very_short", "uncertainty": 0.09,
            "price_ref": 100.0}, ts=1.0))
        await orch.pump()
    _run(drive())
    assert arbiter.last_decision["action"] == "BUY"
    assert veto_q.qsize() >= 1
    veto = veto_q.get_nowait()
    assert veto.payload["reason"] == "max drawdown"
    assert approved_q.qsize() == 0  # NO approved order exists
    assert execution.fills == [] and execution.acct.pos is None
    # The veto is structural, not incidental: EXECUTION is not even
    # subscribed to the decision topic.
    assert TOPIC_DECISION not in execution.topics


def test_execution_rejects_forged_approval():
    """An order.approved without survivor_approved=True is ignored."""
    bus = MessageBus()
    orch = Orchestrator(bus)
    execution = ExecutionAgent()
    orch.register(execution)

    async def drive():
        bus.publish(new_message("survivor", TOPIC_APPROVED, {
            "symbol": "BTCUSDT", "ts": 0, "action": "BUY", "side": 1,
            "qty": 0.1, "price_ref": 100.0, "stop_dist": 0.25,
            "survivor_approved": False, "decision_id": "forged"}, ts=0.0))
        await orch.pump()
        bus.publish(_snapshot_msg(ts=1))
        await orch.pump()
    _run(drive())
    assert execution.rejected_forgeries == 1
    assert execution.fills == [] and execution.acct.pos is None


# ------------------------------------------------------- risk persistence (F-02)
def test_risk_state_persistence_across_restart(tmp_path):
    store = StateStore(str(tmp_path / "state.db"))
    agent = SurvivorAgent(store=store)
    agent.update_equity(1020.0)          # peak 1020 (drawdown 5.9% < 10%)
    assert agent.sv.check(960.0, 1020.0) is False  # daily loss: 960 < 970
    assert agent.sv.halted and agent.sv.reason == "daily loss"
    agent.update_equity(960.0)
    agent.save()
    # "Restart": a fresh agent on the same store resumes the SAME budgets.
    agent2 = SurvivorAgent(store=store)
    assert agent2.sv.halted is True
    assert agent2.sv.reason == "daily loss"
    assert agent2.equity == 960.0 and agent2.peak == 1020.0
    assert agent2.sv.day_start == 1000.0
    # The halt still bites after restart: a BUY is vetoed, not re-allowed.
    assert agent2.sv.check(960.0, 1020.0) is False
    store.close()


# ------------------------------------------------------- MACRO honesty
def test_macro_noop_honesty():
    provider = NoOpMacroProvider()
    assert provider.available is False
    assert provider.events() == []
    agent = MacroAgent(provider=provider)
    bus = MessageBus()
    agent.attach(bus)
    received = bus.subscribe(TOPIC_MACRO, "probe")
    _run(agent.on_message(_snapshot_msg(ts=1000)))
    payload = received.get_nowait().payload
    assert payload["provider"] == "noop" and payload["available"] is False
    assert payload["n_events"] == 0 and payload["events"] == []
    assert "no macro data" in payload["note"]


def test_macro_file_provider_only_reads_the_file(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(json.dumps({"ts": 1500, "title": "FOMC decision",
                                "impact": "high", "currency": "USD"}) + "\n"
                    + json.dumps({"ts": 99999, "title": "Far future",
                                  "impact": "low"}) + "\n"
                    + "not json at all\n")
    provider = FileMacroProvider(path)
    assert provider.available is True
    assert len(provider.events()) == 2 and provider.skipped_lines == 1
    agent = MacroAgent(provider=provider, window_s=3600.0)
    bus = MessageBus()
    agent.attach(bus)
    received = bus.subscribe(TOPIC_MACRO, "probe")
    _run(agent.on_message(_snapshot_msg(ts=1000)))
    payload = received.get_nowait().payload
    assert payload["n_events"] == 1  # only the in-window event
    assert payload["events"][0]["title"] == "FOMC decision"
    # Missing file behaves exactly like the no-op provider (never invented).
    missing = FileMacroProvider(tmp_path / "absent.jsonl")
    assert missing.available is False and missing.events() == []


# ------------------------------------------------------- MEMORY
def test_memory_store_retrieve_roundtrip_base_rate(tmp_path):
    db = tmp_path / "memory.db"
    store = MemoryStore(db)
    assert store.recall([1.0, 0.0, 0.0]) == ([], None)  # unknown, not 0.5
    near = [1.0, 0.0, 0.0]
    for i in range(8):  # 8 near configs that went UP
        store.store("BTCUSDT", 0.0, near, 100.0)
    assert store.resolve("BTCUSDT", 31.0, 101.0) == 8
    for i in range(2):  # 2 near configs that went DOWN
        store.store("BTCUSDT", 40.0, near, 100.0)
    assert store.resolve("BTCUSDT", 71.0, 99.0) == 2
    neighbours, base_rate = store.recall(near, k=10)
    assert len(neighbours) == 10
    assert base_rate == pytest.approx(0.8)  # 8 up / 10 neighbours
    far = [-1.0, 0.0, 0.0]
    _, base_rate_far = store.recall(far, k=10)
    assert base_rate_far == pytest.approx(0.8)  # same 10 rows, distance order only
    store.close()
    # Round-trip: a fresh store on the same file recalls the same base rate.
    store2 = MemoryStore(db)
    assert store2.count() == 10
    assert store2.recall(near, k=10)[1] == pytest.approx(0.8)
    store2.close()


# ------------------------------------------------------- FLOW / LIQUIDITY
def test_flow_and_liquidity_metrics():
    bus = MessageBus()
    orch = Orchestrator(bus)
    flow, liq = FlowAgent(), LiquidityAgent()
    orch.register(flow)
    orch.register(liq)

    async def drive():
        for ts in range(5):
            bus.publish(_snapshot_msg(ts=ts, buy=20.0, sell=2.0,
                                      bid_q=8.0, ask_q=2.0))
            await orch.pump()
    _run(drive())
    m = flow.last_metrics["BTCUSDT"]
    assert m["ofi"] == pytest.approx((20 - 2) / 22, abs=1e-3)
    assert m["hawkes_ratio"] > 0  # sustained aggressive buying
    s = liq.last_state["BTCUSDT"]
    assert s["imbalance"] == pytest.approx((40 - 10) / 50, abs=1e-3)
    assert s["bid_depth"] == pytest.approx(40.0)  # 5 levels x 8
    assert s["spread_bps"] == pytest.approx(1.0)


def test_hunter_detection_types():
    """Both Stage 4 detection types fire end to end from bus messages."""
    bus = MessageBus()
    orch = Orchestrator(bus)
    hunter, flow, liq = HunterAgent(), FlowAgent(), LiquidityAgent()
    for a in (hunter, flow, liq):
        orch.register(a)

    async def drive():
        # Extreme one-sided book -> liquidity_imbalance.
        bus.publish(_snapshot_msg(ts=0, bid_q=9.0, ask_q=1.0))
        await orch.pump()
        # Accelerating aggressive flow -> aggressive_flow_acceleration.
        bus.publish(new_message("flow", TOPIC_FLOW, {
            "symbol": "BTCUSDT", "ts": 1, "mid": 100.0, "net_flow": 18.0,
            "ofi": 0.8, "hawkes_ratio": 2.0, "acceleration": 0.9,
            "flow_z": 2.5, "buy_vol": 20.0, "sell_vol": 2.0}, ts=1.0))
        await orch.pump()
    _run(drive())
    types = {c["detection_type"] for c in hunter.candidates}
    assert types == {"liquidity_imbalance", "aggressive_flow_acceleration"}
    imb = next(c for c in hunter.candidates
               if c["detection_type"] == "liquidity_imbalance")
    assert imb["direction_hint"] == "UP" and 0.0 <= imb["raw_score"] <= 1.0
    assert "direction_hint" in imb and "features" in imb


# ------------------------------------------------------- QUANT / PREDICTOR
def test_quant_predictor_consensus_gates(tmp_path):
    """A live head yields a tradeable consensus; an observe-only head does
    not — the gate is checked on the forecast payload, not on trust."""
    bus = MessageBus()
    orch = Orchestrator(bus)
    predictor = PredictorAgent()
    orch.register(predictor)

    async def drive():
        bus.publish(new_message("quant", TOPIC_FORECAST,
                                _forecast("very_short", ts=5, p_up=0.9,
                                          status="observe_only"), ts=5.0))
        await orch.pump()
        bus.publish(new_message("quant", TOPIC_FORECAST,
                                _forecast("very_short", ts=5, p_up=0.9,
                                          status="live"), ts=5.0))
        await orch.pump()
    _run(drive())
    c = predictor.last_consensus
    assert c["tradeable"] is True and c["chosen_horizon"] == "very_short"
    assert c["direction"] == "UP" and c["p_up"] == 0.9


def test_quant_emits_full_prediction_objects(tmp_path):
    orch = build_system(memory_db=str(tmp_path / "memory.db"),
                        warmup_labels=10 ** 9, horizons=["very_short"])

    async def drive():
        await orch.start()
        for t in list(synthetic(1, 60)):
            await orch.step(t)
        await orch.stop()
    _run(drive())
    quant = orch.by_name["quant"]
    assert quant.last_forecasts, "QUANT emitted no forecast in 60 ticks"
    pred = next(iter(quant.last_forecasts.values()))
    for field in ("direction", "p_up", "confidence_interval",
                  "expected_move_bps", "horizon", "invalidating_conditions",
                  "supporting_evidence", "model_disagreement", "uncertainty",
                  "status"):
        assert field in pred, f"Prediction missing Part 7 field {field}"
    assert orch.by_name["predictor"].last_consensus is not None
    assert orch.by_name["predictor"].last_consensus["tradeable"] is False


# ------------------------------------------------------- ARBITER
def _arbiter_chain():
    bus = MessageBus()
    orch = Orchestrator(bus)
    arbiter = ArbiterAgent()
    orch.register(arbiter)
    return bus, orch, arbiter


def _decide(bus, orch, consensus, macro=None):
    async def drive():
        bus.publish(new_message("liquidity", TOPIC_LIQUIDITY,
                                {"symbol": "BTCUSDT", "ts": 0, "mid": 100.0,
                                 "bid_depth": 5.0, "ask_depth": 5.0,
                                 "imbalance": 0.0, "spread_bps": 1.0,
                                 "top_bid_share": 0.2, "top_ask_share": 0.2,
                                 "depth_delta_proxy": 0.0, "replenishment": 0.0},
                                ts=0.0))
        await orch.pump()
        if macro is not None:
            bus.publish(new_message("macro", TOPIC_MACRO, macro, ts=0.0))
            await orch.pump()
        bus.publish(new_message("predictor", TOPIC_CONSENSUS, consensus, ts=0.0))
        await orch.pump()
    _run(drive())


def _consensus(p_up=0.9, tradeable=True, regime=("ACTIVE", 0.7)):
    return {"symbol": "BTCUSDT", "ts": 0, "tradeable": tradeable,
            "direction": "UP" if p_up > 0.55 else "FLAT", "p_up": p_up,
            "p_down": round(1 - p_up, 3), "chosen_horizon": "very_short",
            "confidence_interval": [0.8, 0.98], "expected_move_bps": 12.0,
            "uncertainty": 0.09, "model_disagreement": 0.05,
            "regime": list(regime), "all_horizons": {"very_short": p_up},
            "reason": ""}


def test_arbiter_buy_wait_reject():
    bus, orch, arbiter = _arbiter_chain()
    _decide(bus, orch, _consensus(p_up=0.9))
    assert arbiter.last_decision["action"] == "BUY"
    assert arbiter.last_decision["edge_bps"] > 0
    assert arbiter.last_decision["reasons"]
    _decide(bus, orch, _consensus(p_up=0.5, tradeable=False))
    assert arbiter.last_decision["action"] == "WAIT"
    _decide(bus, orch, _consensus(p_up=0.9, regime=("STRESSED", 0.9)))
    assert arbiter.last_decision["action"] == "REJECT"
    assert any("STRESSED" in r for r in arbiter.last_decision["reasons"])
    _decide(bus, orch, _consensus(p_up=0.9), macro={
        "symbol": "BTCUSDT", "ts": 0, "provider": "file", "available": True,
        "n_events": 1,
        "events": [{"ts": 100, "title": "FOMC decision", "impact": "high"}],
        "note": ""})
    assert arbiter.last_decision["action"] == "REJECT"
    assert any("FOMC" in r for r in arbiter.last_decision["reasons"])


# ------------------------------------------------------- RADAR
def test_radar_feed_health_and_typed_events():
    bus = MessageBus()
    radar = RadarAgent()
    radar.attach(bus)
    snaps = bus.subscribe(TOPIC_SNAPSHOT, "probe")
    assert radar.health_snapshot(0.0)["BTCUSDT"]["data_ok"] is True  # no data yet: not stale
    radar.ingest_tick(_tick(100), symbol="BTCUSDT")
    assert snaps.qsize() == 1
    snap = snaps.get_nowait().payload
    assert snap["mid"] == pytest.approx(100.0) and snap["symbol"] == "BTCUSDT"
    assert snap["feed"]["data_ok"] is True
    # 60 event-seconds of silence => the feed is down, not "quiet".
    assert radar.health_snapshot(160.0)["BTCUSDT"]["data_ok"] is False
    # Stage 1 typed BookUpdate becomes a snapshot (book-first, no invented trades).
    radar.ingest_event(BookUpdate(exchange="okx", symbol="ETHUSDT", ts=200.0,
                                  ingest_ts=200.0,
                                  bids=[(99.0, 3.0)], asks=[(101.0, 3.0)],
                                  is_snapshot=True))
    snap2 = snaps.get_nowait().payload
    assert snap2["symbol"] == "ETHUSDT" and snap2["buy_vol"] == 0.0


# ------------------------------------------------------- end to end
def test_end_to_end_tick_pipeline(tmp_path):
    """RADAR snapshot -> FLOW/LIQUIDITY -> QUANT/PREDICTOR -> HUNTER ->
    ARBITER -> SURVIVOR -> EXECUTION on synthetic ticks (150 ticks)."""
    orch = build_system(memory_db=str(tmp_path / "memory.db"),
                        warmup_labels=50, horizons=["very_short"])

    async def drive():
        await orch.start()
        for t in list(synthetic(1, 150)):
            await orch.step(t)
        await orch.stop()
    _run(drive())
    h = orch.health()
    for name in ("flow", "liquidity", "quant", "macro", "memory"):
        assert h["agents"][name]["messages_processed"] > 0, name
    assert h["agents"]["predictor"]["messages_processed"] > 0
    assert h["agents"]["arbiter"]["messages_processed"] > 0
    assert h["bus"]["dropped"] == 0
    assert all(v["errors"] == 0 for v in h["agents"].values())
    decision = orch.by_name["arbiter"].last_decision
    assert decision is not None and decision["action"] in ("WAIT", "REJECT")
    assert decision["reasons"]  # every decision carries its reasons
    assert orch.by_name["execution"].fills == []  # WAIT => no order, no fill


def test_decision_chain_buy_to_fill(tmp_path):
    """Injected tradeable consensus -> ARBITER BUY -> SURVIVOR approved ->
    EXECUTION fill on the next tick's book (paper only)."""
    bus = MessageBus()
    orch = Orchestrator(bus)
    arbiter, survivor, execution = ArbiterAgent(), SurvivorAgent(), ExecutionAgent()
    radar = RadarAgent()
    for a in (radar, arbiter, survivor, execution):
        orch.register(a)

    async def drive():
        await orch.start()
        bus.publish(new_message("liquidity", TOPIC_LIQUIDITY,
                                {"symbol": "BTCUSDT", "ts": 0, "mid": 100.0,
                                 "bid_depth": 5.0, "ask_depth": 5.0,
                                 "imbalance": 0.0, "spread_bps": 1.0,
                                 "top_bid_share": 0.2, "top_ask_share": 0.2,
                                 "depth_delta_proxy": 0.0, "replenishment": 0.0},
                                ts=0.0))
        await orch.pump()
        bus.publish(new_message("predictor", TOPIC_CONSENSUS,
                                _consensus(p_up=0.9), ts=0.0))
        await orch.pump()
        assert arbiter.last_decision["action"] == "BUY"
        # The approved order executes on the NEXT tick's book (latency).
        await orch.step(_tick(1))
        await orch.stop()
    _run(drive())
    assert execution.fills, "approved BUY never filled"
    assert execution.fills[0]["kind"] == "open"
    assert execution.acct.pos is not None
