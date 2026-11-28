"""Stage 8 tests: integrated v2 paper trading runtime (Part 10).

- PAPER-only guard (LIVE config raises, at env level and at Config).
- Full lifecycle on hand-built ticks with an injected consensus (the
  Stage 6/7 planted-edge pattern): entry, partial fill, target exit,
  fees, funding (canned rate + unavailable), ledger completeness,
  equity / drawdown math vs an independent recomputation.
- Synthetic-mode run: the real QUANT path on the synthetic generator —
  no trades are claimed (the trust gate needs ~18k ticks on this edge,
  see test_trust_timescale_measurement); the run proves the runtime
  holds together, records honestly, and charges no funding it never saw.
- Relay persistence (the Stage 8 proof): an uninterrupted run vs a
  relayed run (stop, fresh runtime, same state dir) — positions,
  working orders, ledger, budgets, halt state and learned state all
  identical / continuous.
- GTC expiry (v1's 30 s TTL): a resting GTC limit expires, is
  cancelled with a logged event, and never fills afterwards.
- Funding wiring: RADAR perps Funding events -> market.funding on the
  bus (recorded mode); charging + unavailable on the runtime bus.
- data_ok gating: feed down -> QUANT heads forced observe-only via the
  Stage 3 monitor path; recovery lifts it.
- Error counting: 5 errors -> SURVIVOR halt, no approvals afterwards;
  record_ok resets; orchestrator-counted agent errors feed the counter.
- Recorded-replay determinism: same recording -> same ledger, twice.
- Live recorder with canned adapters: raw JSONL lands under state/raw.

No real network anywhere. Cwd-independent (tmp_path + Path(__file__)
only) and proxy-proof (conftest sanitizer). All market results are
SYNTHETIC (deterministic generator / hand-built books, planted edges)
and labeled as such.
"""
import asyncio
import json
import os
from pathlib import Path

import pytest

from core.agents.messages import (TOPIC_APPROVED, TOPIC_CONSENSUS,
                                  TOPIC_FEED_HEALTH, TOPIC_FUNDING,
                                  TOPIC_MEMORY, TOPIC_MONITOR, new_message)
from core.config import Config
from core.horizons import MultiHorizonLPI
from core.monitoring import CalibrationMonitor
from core.paper_runtime import PaperRuntime, config_from_env
from core.replay import synthetic
from core.types import Tick
from data.adapters.base import ExchangeAdapter
from data.replay import replay_files
from data.types import BookUpdate, Funding, Trade


def _run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------- tick builders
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


def _trusted_monitor(ts=70):
    """A monitor payload claiming very_short is trusted (skill 0.15,
    n=500, live). The real QUANT monitor on the synthetic edge reports
    the head UNTRUSTED (skill ~0.0 — see the trust-timescale test), so a
    lifecycle test that wants the injected consensus to actually trade
    must stand in the trust state the way the Stage 7 e2e did, where no
    monitor existed at all. This injects the TRUST state only; the
    lifecycle (entry/exit/fees/funding/ledger) is what is under test,
    not the trust gate itself."""
    return {"symbol": "BTCUSDT", "ts": ts,
            "heads": {"very_short": {"monitor": {
                "trusted": True, "skill": 0.15, "n": 500, "status": "live",
                "skill_by_regime": {}}}}}


def _friendly_memory(ts=70):
    """A MEMORY recall payload that does NOT contradict a BUY
    (base_rate 0.6 on 20 neighbours). The real MEMORY on flat synthetic
    ticks resolves every outcome to 0.0 (price never rose), so its
    recall is base_rate 0.0 — which the ARBITER's memory-contradiction
    gate (Part 8, gate 9) correctly REJECTs a BUY against. Same standing
    as the monitor above: the lifecycle tests inject the state in which
    a BUY is warranted; the memory gate itself is covered by its own
    Stage 5 tests."""
    return {"symbol": "BTCUSDT", "ts": ts, "features": [0.0] * 6,
            "n_neighbours": 20, "base_rate": 0.6, "k": 20}


def _approved(ts=70, qty=6.0, side=1, **over):
    d = {"symbol": "BTCUSDT", "ts": ts,
         "action": "BUY" if side > 0 else "SELL", "side": side, "qty": qty,
         "price_ref": 100.0, "stop_dist": 0.25, "survivor_approved": True,
         "decision_id": "d1"}
    d.update(over)
    return d


def _flat_ticks(n, mid=100.0):
    return [_tick(ts, mid=mid) for ts in range(n)]


def _gen_with_injections(ticks, rt, inject):
    """Yield ticks; before yielding the tick whose ts is in ``inject``,
    publish the bus message(s) built by ``inject[ts]`` on the runtime
    bus. ``inject`` maps ts -> (topic, payload) or a list of them (the
    monitor/memory, when present, must precede the consensus in the
    list, so ARBITER holds that state when it decides). Deterministic:
    the messages are delivered by the pump of the tick they precede.

    Pump-ordering note: ``pump()`` delivers one round's messages
    concurrently in ARBITER's topic order — TOPIC_CONSENSUS first,
    TOPIC_MONITOR/TOPIC_MEMORY later — so a monitor/memory published in
    the same round as a consensus would land AFTER the decision it was
    meant to inform. For those two state topics the generator ALSO sets
    the ARBITER attribute directly (same payload; the bus copy still
    arrives in the pump and is idempotent)."""
    arbiter = rt.orch.by_name["arbiter"]
    for tick in ticks:
        if tick.ts in inject:
            v = inject[tick.ts]
            msgs = v if isinstance(v, list) else [v]
            for topic, payload in msgs:
                rt.bus.publish(new_message("test", topic, payload,
                                           ts=float(tick.ts)))
                if topic == TOPIC_MONITOR:
                    arbiter._monitor = payload
                elif topic == TOPIC_MEMORY:
                    arbiter._memory = payload
        yield tick


def _lifecycle_ticks():
    """Flat 0..69, planted imbalance at 70, thin ask book at 71
    (partial fill 5.0/6.0), price runs to the target by tick 75."""
    ticks = _flat_ticks(70)
    ticks.append(_tick(70, bid_q=9.0, ask_q=1.0, buy=50.0, sell=5.0))
    ticks.append(_tick(71, ask_q=1.0))  # 5.0 total ask depth -> partial
    ticks.append(_tick(72, mid=100.1))
    ticks.append(_tick(73, mid=100.2))
    ticks.append(_tick(74, mid=100.3))
    ticks.append(_tick(75, mid=100.5))  # best bid 100.495 >= target ~100.425
    ticks.extend(_tick(ts, mid=100.5) for ts in range(76, 80))
    return ticks


def _relay_ticks():
    """Same open as the lifecycle, then flat: the position stays open
    past tick 85 (time exit would be tick 71+30=101)."""
    ticks = _flat_ticks(70)
    ticks.append(_tick(70, bid_q=9.0, ask_q=1.0, buy=50.0, sell=5.0))
    ticks.append(_tick(71, ask_q=1.0))
    ticks.extend(_tick(ts, mid=100.0) for ts in range(72, 130))
    return ticks


# ------------------------------------------------------- PAPER guard
def test_paper_guard_rejects_live_config(monkeypatch):
    monkeypatch.setenv("TRADING_MODE", "LIVE")
    monkeypatch.delenv("LIVE_TRADING_ENABLED", raising=False)
    with pytest.raises(RuntimeError):
        config_from_env()
    monkeypatch.setenv("TRADING_MODE", "PAPER")
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(RuntimeError):
        config_from_env()
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    cfg = config_from_env()
    assert cfg.trading_mode == "PAPER"
    assert cfg.initial_capital == pytest.approx(1000.0)
    with pytest.raises(RuntimeError):
        Config(trading_mode="LIVE")
    with pytest.raises(RuntimeError):
        Config(live_trading_enabled=True)
    with pytest.raises(ValueError):
        Config(gtc_ttl_s=0)
    assert Config().gtc_ttl_s == pytest.approx(30.0)


def test_runtime_rejects_live_cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("TRADING_MODE", "LIVE")
    monkeypatch.delenv("LIVE_TRADING_ENABLED", raising=False)
    with pytest.raises(RuntimeError):
        PaperRuntime(mode="synthetic", state_dir=tmp_path)
    monkeypatch.setenv("TRADING_MODE", "PAPER")
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "true")
    with pytest.raises(RuntimeError):
        PaperRuntime(mode="synthetic", state_dir=tmp_path)
    monkeypatch.setenv("LIVE_TRADING_ENABLED", "false")
    # A PAPER runtime constructs fine.
    rt = PaperRuntime(mode="synthetic", state_dir=tmp_path,
                      synthetic_n=1)
    assert rt.cfg.trading_mode == "PAPER"
    _run(rt.stop())


# ------------------------------------------------------- full lifecycle (SYNTHETIC)
def test_full_lifecycle_entries_exits_fees_partial_fills(tmp_path):
    """Injected BUY consensus -> SURVIVOR approves 6.0 -> thin tick-71
    book fills 5.0 (PARTIALLY_FILLED) -> price runs to the target ->
    close. Ledger + equity are recomputed independently below."""
    ticks = _lifecycle_ticks()
    rt = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)
    # The generator needs the runtime to publish on its bus: point the
    # tick source at it after constructing the runtime.
    rt._ticks_source = _gen_with_injections(
        ticks, rt, {70: [(TOPIC_MONITOR, _trusted_monitor(70)), (TOPIC_MEMORY, _friendly_memory(70)), (TOPIC_CONSENSUS, _consensus(70))]})
    rep = _run(rt.run())

    assert rep["data_provenance"] == "synthetic (hand-built ticks)"
    assert rep["n_trades"] == 1
    trade = rep["ledger"][0]
    assert trade["reason"] == "target"
    assert trade["qty"] == pytest.approx(5.0)  # filled, not requested 6.0
    assert trade["entry"] == pytest.approx(100.025)
    assert trade["exit"] > trade["entry"]
    # Fills: one open (partial) + one close.
    opens = [f for f in rep["fills"] if f["kind"] == "open"]
    closes = [f for f in rep["fills"] if f["kind"] == "close"]
    assert len(opens) == 1 and len(closes) == 1
    assert opens[0]["qty"] == pytest.approx(5.0)
    assert opens[0]["requested_qty"] == pytest.approx(6.0)
    assert opens[0]["status"] == "PARTIALLY_FILLED"
    assert closes[0]["qty"] == pytest.approx(5.0)
    assert closes[0]["reason"] == "target"
    assert closes[0]["price"] == pytest.approx(trade["exit"])
    # Fees: entry fee + exit fee on the filled qty, taker rate.
    entry_fee = 5.0 * 100.025 * 0.0004
    exit_fee = 5.0 * trade["exit"] * 0.0004
    assert rep["fees_paid"] == pytest.approx(round(entry_fee + exit_fee, 4),
                                             abs=1e-9)
    # Independent recomputation of the ledger pnl + equity.
    gross = (trade["exit"] - trade["entry"]) * 5.0
    assert trade["pnl"] == pytest.approx(gross - entry_fee - exit_fee)
    assert rep["cash"] == pytest.approx(1000.0 + trade["pnl"]
                                        - rep["funding_paid"])
    assert rep["equity"] == pytest.approx(rep["cash"] + rep["unrealized_pnl"])
    assert rep["unrealized_pnl"] == pytest.approx(0.0)  # flat after close
    assert rep["position"] is None
    assert rep["drawdown"] == pytest.approx(0.0)  # a winning trade
    assert rep["funding_status"].startswith("no funding rate seen")
    assert rep["funding_paid"] == pytest.approx(0.0)
    assert rep["halted"] is False


def test_funding_charged_and_unavailable_on_runtime_bus(tmp_path):
    """A position is opened through the runtime; a canned funding rate
    published on the bus is charged (payment = side*qty*price*rate),
    and a None rate is recorded unavailable and charges 0."""
    ticks = _relay_ticks()[:90]  # position opens at 71, still open at 89
    rt = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)
    rt._ticks_source = _gen_with_injections(ticks, rt, {
        70: [(TOPIC_MONITOR, _trusted_monitor(70)), (TOPIC_MEMORY, _friendly_memory(70)), (TOPIC_CONSENSUS, _consensus(70))],
        # Funding lands at tick 80 (position open, entry 100.025, qty 5.0)
        80: (TOPIC_FUNDING, {"symbol": "BTCUSDT", "rate": 0.0001,
                             "ts": 80.0, "next_funding_ts": 80.0 + 28800}),
        85: (TOPIC_FUNDING, {"symbol": "BTCUSDT", "rate": None,
                             "ts": 85.0, "next_funding_ts": None}),
    })
    rep = _run(rt.run())
    ex = rt.execution
    assert rep["funding_events"] == 0  # bus-injected, not RADAR-routed
    pays = [p for p in ex.funding_payments if p["status"] == "accrued"]
    assert len(pays) == 1
    assert pays[0]["payment"] == pytest.approx(1 * 5.0 * 100.025 * 0.0001)
    assert pays[0]["rate"] == pytest.approx(0.0001)
    unavail = [p for p in ex.funding_payments if p["status"] == "unavailable"]
    assert len(unavail) == 1
    assert unavail[0]["payment"] == pytest.approx(0.0)
    assert rep["funding_paid"] == pytest.approx(5.0 * 100.025 * 0.0001,
                                                abs=1e-6)
    # Cash reflects the funding payment exactly.
    assert rep["cash"] == pytest.approx(1000.0 - 5.0 * 100.025 * 0.0004
                                        - rep["funding_paid"])
    assert rep["funding_unavailable"] == 1


# ------------------------------------------------------- synthetic mode (SYNTHETIC)
def test_synthetic_mode_runs_clean_without_trades(tmp_path):
    """The real QUANT path on the synthetic generator: no trade is
    claimed (the trust gate needs ~18k ticks on this edge — see
    test_trust_timescale_measurement). The run proves the runtime holds
    together, learns, and records honestly."""
    rt = PaperRuntime(mode="synthetic", state_dir=tmp_path,
                      warmup_labels=100, synthetic_n=1500)
    rep = _run(rt.run())
    assert rep["data_provenance"] == "synthetic"
    assert rep["ticks"] == 1500
    assert rep["n_trades"] == 0 and rep["n_fills"] == 0
    assert rep["equity"] == pytest.approx(1000.0)
    assert rep["cash"] == pytest.approx(1000.0)
    assert rep["fees_paid"] == pytest.approx(0.0)
    assert rep["funding_status"].startswith("no funding rate seen")
    assert rep["funding_paid"] == pytest.approx(0.0)
    assert rep["halted"] is False
    assert rep["feed_health"]["BTCUSDT"]["data_ok"] is True
    assert rep["feed_health"]["BTCUSDT"]["n_events"] == 1500
    assert rep["memory_rows"] == 1500
    vs = rep["skill_table"]["very_short"]
    assert vs["n"] > 1000  # the head learned on the run
    assert vs["skill_cal"] is not None


def test_synthetic_skip_steps_the_right_window(tmp_path):
    """Regression (Stage 8 CLI check): ``synthetic_n`` is the number of
    ticks to RUN after the skip, not the size of the generated stream.
    n=44, skip=86 must step ticks 86..129 — generating only n ticks and
    skipping all of them used to step 0."""
    rt = PaperRuntime(mode="synthetic", state_dir=tmp_path,
                      warmup_labels=100, synthetic_n=44, synthetic_skip=86)
    rep = _run(rt.run())
    assert rep["ticks"] == 44
    assert rep["memory_rows"] == 44
    # The last stepped tick is 129: the window is 86..129, not 0..43.
    assert rt.orch.by_name["quant"].last_tick_ts == pytest.approx(129.0)


# ------------------------------------------------------- relay persistence (the proof)
def _relay_run(tmp_path, ticks_slice, inject, warmup_labels=100):
    rt = PaperRuntime(mode="ticks", state_dir=tmp_path,
                      warmup_labels=warmup_labels)
    rt._ticks_source = _gen_with_injections(ticks_slice, rt, inject)
    return rt, _run(rt.run())


def test_relay_mid_position_matches_uninterrupted(tmp_path):
    """THE relay proof (position): run A stops at tick 85 with the
    position open; run B on the same state dir continues to 129. The
    relayed run's final report must equal an uninterrupted 0..129 run
    on every lifecycle + learned-state number."""
    ticks = _relay_ticks()
    inject = {70: [(TOPIC_MONITOR, _trusted_monitor(70)), (TOPIC_MEMORY, _friendly_memory(70)), (TOPIC_CONSENSUS, _consensus(70))]}
    # Arm 1: relayed.
    rt1, rep1 = _relay_run(tmp_path, ticks[:86], inject)
    assert rep1["position"] is not None
    assert rep1["position"]["qty"] == pytest.approx(5.0)
    assert rep1["n_trades"] == 0  # not closed yet
    assert rep1["halted"] is False
    # The fresh runtime loads the open position before stepping a tick.
    rt2 = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)
    assert rt2.execution.acct.pos is not None
    assert rt2.execution.acct.pos.qty == pytest.approx(5.0)
    assert rt2.execution.acct.pos.entry == pytest.approx(100.025)
    assert rt2.survivor.sv.positions["BTCUSDT"]["qty"] == pytest.approx(5.0)
    rt2._ticks_source = _gen_with_injections(ticks[86:], rt2, {})
    rep2 = _run(rt2.run())
    # Arm 2: uninterrupted, fresh state dir.
    rtU, repU = _relay_run(tmp_path / "uninterrupted", ticks, inject)
    for key in ("equity", "cash", "peak", "drawdown", "fees_paid",
                "funding_paid", "n_trades", "n_fills", "memory_rows"):
        assert rep2[key] == repU[key], f"relay diverged on {key}: " \
            f"{rep2[key]!r} != {repU[key]!r}"
    # "ticks" is per-run in the report: the relay proof is the SUM.
    assert rep1["ticks"] + rep2["ticks"] == repU["ticks"]
    assert rep2["ledger"] == repU["ledger"]
    assert rep2["fills"] == repU["fills"]
    assert rep2["position"] == repU["position"]
    assert rep2["skill_table"] == repU["skill_table"]
    # Learned state, compared directly (not just through the report).
    assert rt2.quant.engine.state_dict() == rtU.quant.engine.state_dict()
    assert rt2.quant.regime.state_dict() == rtU.quant.regime.state_dict()
    assert rt2.orch.by_name["hunter"].engine.state_dict() == \
        rtU.orch.by_name["hunter"].engine.state_dict()
    # The trade closed by time exit at tick 101 in both arms.
    assert rep2["n_trades"] == 1
    assert rep2["ledger"][0]["reason"] == "time"
    assert rep2["ledger"][0]["close_ts"] == 101


def test_relay_resting_gtc_limit_survives(tmp_path):
    """THE relay proof (working order): a GTC limit rests at tick 70;
    run A stops at 80 with it working; run B continues and the order
    fills on a trade-through at tick 90. Identical to uninterrupted."""
    ticks = _flat_ticks(70)
    ticks.append(_tick(70, bid_q=5.0, ask_q=5.0))
    ticks.extend(_tick(ts, mid=100.0) for ts in range(71, 90))
    # Trade-through at 90: ask 99.85 < limit 99.9. The flat ticks'
    # sell_vol already consumed the 25.0 queue ahead (5.0/tick), so the
    # whole 6.0 fills as maker at 99.9.
    ticks.append(Tick(90,
                      tuple((99.9 - 0.005 - i * 0.01, 5.0) for i in range(5)),
                      tuple((99.85 + i * 0.01, 5.0) for i in range(5)),
                      5.0, 30.0))
    ticks.extend(_tick(ts, mid=100.0) for ts in range(91, 101))
    limit_approval = _approved(
        ts=70, qty=6.0, side=1, order_type="limit", limit_price=99.9,
        tif="GTC")
    inject = {70: (TOPIC_APPROVED, limit_approval)}
    rt1, rep1 = _relay_run(tmp_path, ticks[:81], inject)
    assert rep1["working_order"] is not None
    assert rep1["working_order"]["remaining"] == pytest.approx(6.0)
    assert rep1["working_order"]["order_type"] == "limit"
    assert rep1["position"] is None
    rt2 = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)
    w = rt2.execution._working
    assert w is not None
    assert w.order.order_id == rep1["working_order"]["order_id"]
    assert w.remaining == pytest.approx(6.0)
    assert w.order.limit_price == pytest.approx(99.9)
    rt2._ticks_source = _gen_with_injections(ticks[81:], rt2, {})
    rep2 = _run(rt2.run())
    rtU, repU = _relay_run(tmp_path / "uninterrupted", ticks, inject)
    for key in ("equity", "cash", "peak", "fees_paid", "n_trades",
                "n_fills", "memory_rows"):
        assert rep2[key] == repU[key], f"relay diverged on {key}"
    # "ticks" is per-run in the report: the relay proof is the SUM.
    assert rep1["ticks"] + rep2["ticks"] == repU["ticks"]
    assert rep2["fills"] == repU["fills"]
    assert rep2["position"] == repU["position"]
    assert rep2["position"]["qty"] == pytest.approx(6.0)
    assert rep2["position"]["entry"] == pytest.approx(99.9)
    opens = [f for f in rep2["fills"] if f["kind"] == "open"]
    assert len(opens) == 1
    assert opens[0]["qty"] == pytest.approx(6.0)
    assert opens[0]["status"] == "FILLED"
    assert opens[0]["liquidity"] == "maker"
    assert opens[0]["fee_rate"] == pytest.approx(0.0002)


def test_relay_halt_and_budgets_survive(tmp_path):
    """Halt state + budgets survive a relay: a halted runtime restarts
    halted (no cleared halts, no renewed budgets), and manual resume
    still works afterwards."""
    ticks = _relay_ticks()
    rt1 = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)
    rt1._ticks_source = _gen_with_injections(
        ticks[:90], rt1, {70: [(TOPIC_MONITOR, _trusted_monitor(70)), (TOPIC_MEMORY, _friendly_memory(70)), (TOPIC_CONSENSUS, _consensus(70))]})

    async def drive1():
        # Drive manually (not run()): the errors must be recorded while
        # the runtime is still up, so the halt is persisted by stop().
        await rt1.orch.start()
        for tick in rt1._ticks_source:
            await rt1._step_tick("BTCUSDT", tick)
        for _ in range(5):
            rt1.record_error("test")
        assert rt1.survivor.sv.halted is True
        assert "repeated errors" in rt1.survivor.sv.reason
        rep = rt1.report()
        await rt1.stop()
        return rep

    rep1 = _run(drive1())
    assert rep1["position"] is not None  # position open, halt is separate
    eq1, peak1, day1 = rep1["equity"], rep1["peak"], rep1["day_start"]
    rt2 = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)
    assert rt2.survivor.sv.halted is True
    assert "repeated errors" in rt2.survivor.sv.reason
    assert rt2.survivor.sv.error_count == 5
    assert rt2.execution.acct.equity == pytest.approx(eq1)
    assert rt2.execution.acct.peak == pytest.approx(peak1)
    assert rt2.survivor.sv.day_start == pytest.approx(day1)
    # No approvals while halted, even with a fresh BUY consensus. Drive
    # manually again: manual_resume must run while the store is open
    # (run() closes it), so the resume is persisted by stop().
    rt2._ticks_source = _gen_with_injections(
        ticks[90:100], rt2, {90: [(TOPIC_MONITOR, _trusted_monitor(90)), (TOPIC_MEMORY, _friendly_memory(90)), (TOPIC_CONSENSUS, _consensus(90))]})
    approved_q = rt2.bus.subscribe(TOPIC_APPROVED, "probe")

    async def drive2():
        await rt2.orch.start()
        for tick in rt2._ticks_source:
            await rt2._step_tick("BTCUSDT", tick)
        rep = rt2.report()
        # Manual resume (the only un-halt path) still works after relay.
        rt2.survivor.manual_resume(actor="test")
        assert rt2.survivor.sv.halted is False
        await rt2.stop()
        return rep

    rep2 = _run(drive2())
    assert approved_q.qsize() == 0
    assert rep2["halted"] is True
    assert rep2["equity"] == pytest.approx(eq1)


# ------------------------------------------------------- GTC expiry
def test_gtc_expiry_cancels_and_never_fills(tmp_path):
    """A resting GTC limit (decision ts 70, TTL 30 s) is cancelled at
    tick 101 (101-70=31 > 30) with a logged expiry event; a trade-through
    at tick 102 then fills nothing."""
    ticks = _flat_ticks(70)
    ticks.append(_tick(70))
    ticks.extend(_tick(ts, mid=100.0) for ts in range(71, 102))
    ticks.append(Tick(102,
                      tuple((99.9 - 0.005 - i * 0.01, 5.0) for i in range(5)),
                      tuple((99.85 + i * 0.01, 5.0) for i in range(5)),
                      5.0, 30.0))
    ticks.extend(_tick(ts, mid=100.0) for ts in range(103, 110))
    rt = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)
    rt._ticks_source = _gen_with_injections(ticks, rt, {
        70: (TOPIC_APPROVED, _approved(
            ts=70, qty=6.0, side=1, order_type="limit", limit_price=99.9,
            tif="GTC"))})
    rep = _run(rt.run())
    cancelled = [f for f in rep["fills"] if f["status"] == "CANCELLED"]
    assert len(cancelled) == 1
    assert "expired" in cancelled[0]["note"]
    assert cancelled[0]["ts"] == 101
    assert cancelled[0]["kind"] == "order"
    assert [f for f in rep["fills"] if f["kind"] == "open"] == []
    assert rep["position"] is None
    assert rep["working_order"] is None


def test_gtc_fills_before_expiry(tmp_path):
    """Control arm: the same resting limit fills on a trade-through at
    tick 85 (85-70=15 < 30) — expiry is a deadline, not a ban."""
    ticks = _flat_ticks(70)
    ticks.append(_tick(70))
    ticks.extend(_tick(ts, mid=100.0) for ts in range(71, 85))
    ticks.append(Tick(85,
                      tuple((99.9 - 0.005 - i * 0.01, 5.0) for i in range(5)),
                      tuple((99.85 + i * 0.01, 5.0) for i in range(5)),
                      5.0, 30.0))
    ticks.extend(_tick(ts, mid=100.0) for ts in range(86, 95))
    rt = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)
    rt._ticks_source = _gen_with_injections(ticks, rt, {
        70: (TOPIC_APPROVED, _approved(
            ts=70, qty=6.0, side=1, order_type="limit", limit_price=99.9,
            tif="GTC"))})
    rep = _run(rt.run())
    opens = [f for f in rep["fills"] if f["kind"] == "open"]
    assert len(opens) == 1
    assert opens[0]["qty"] == pytest.approx(6.0)
    assert opens[0]["status"] == "FILLED"
    assert opens[0]["avg_price"] == pytest.approx(99.9)
    assert opens[0]["liquidity"] == "maker"
    assert rep["position"]["qty"] == pytest.approx(6.0)


# ------------------------------------------------------- data_ok gating
def test_data_ok_gate_forces_observe_only(tmp_path):
    """RADAR feed_health down -> QUANT forces every head observe-only
    through the Stage 3 monitor path (forced event recorded, distinct
    from a skill demotion); recovery lifts it. No tradeable forecast
    is emitted while the feed is down."""
    mon = CalibrationMonitor(30)
    mon.force_observe_only("feed down")
    assert mon.status == "observe_only"
    assert mon.forced_observe_only is True
    assert mon.events[-1]["kind"] == "forced_observe_only"
    mon.force_observe_only("again")  # idempotent
    assert len([e for e in mon.events
                if e["kind"] == "forced_observe_only"]) == 1
    mon.clear_forced_observe_only()
    assert mon.status == "live"
    assert mon.forced_observe_only is False

    rt = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)

    async def drive():
        await rt.orch.start()
        # Feed down for BTCUSDT.
        rt.bus.publish(new_message(
            "test", TOPIC_FEED_HEALTH,
            {"feeds": {"BTCUSDT": {"symbol": "BTCUSDT", "data_ok": False,
                                   "staleness_s": 30.0, "n_events": 10,
                                   "gaps": 0}}}, ts=100.0))
        await rt.orch.pump()
        quant = rt.orch.by_name["quant"]
        assert quant.feed_ok is False
        assert all(m.forced_observe_only
                   for m in quant.engine.monitors.values())
        # One tick still arrives (the stale-data case): the snapshot is
        # handled while the forced demotion is still in force, so the
        # forecast for that tick is observe_only — and the monitor
        # events prove the FORCED path fired, not the skill path.
        await rt.orch.step(_tick(100), symbol="BTCUSDT")
        assert all(p["status"] == "observe_only"
                   for p in quant.last_forecasts.values())
        forced = [e for m in quant.engine.monitors.values()
                  for e in m.events if e["kind"] == "forced_observe_only"]
        assert forced, "no forced-observe-only event recorded"
        # RADAR's own verdict on the next tick is healthy again (ticks
        # ARE arriving) — the gate is for the stale-data window, and the
        # durable halt for a truly dead feed is SURVIVOR's feed-outage
        # path (Stage 6). The forced demotion lifts with the recovery.
        assert quant.feed_ok is True
        assert all(not m.forced_observe_only
                   for m in quant.engine.monitors.values())
        # Forcing again, then an explicit recovery, exercises both
        # transitions without a tick in between.
        rt.bus.publish(new_message(
            "test", TOPIC_FEED_HEALTH,
            {"feeds": {"BTCUSDT": {"symbol": "BTCUSDT", "data_ok": False,
                                   "staleness_s": 45.0, "n_events": 11,
                                   "gaps": 0}}}, ts=101.0))
        await rt.orch.pump()
        assert quant.feed_ok is False
        rt.bus.publish(new_message(
            "test", TOPIC_FEED_HEALTH,
            {"feeds": {"BTCUSDT": {"symbol": "BTCUSDT", "data_ok": True,
                                   "staleness_s": 0.0, "n_events": 12,
                                   "gaps": 0}}}, ts=102.0))
        await rt.orch.pump()
        assert quant.feed_ok is True
        assert all(not m.forced_observe_only
                   for m in quant.engine.monitors.values())
        await rt.stop()
    _run(drive())


# ------------------------------------------------------- error counting
def test_error_count_halt_five_errors_no_approvals(tmp_path):
    rt = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)
    for _ in range(4):
        assert rt.record_error("test") is None
    assert rt.survivor.sv.halted is False
    ev = rt.record_error("test")
    assert ev is not None
    assert rt.survivor.sv.halted is True
    assert "repeated errors" in rt.survivor.sv.reason
    assert rt.errors_recorded == 5
    # record_ok resets the count: 4 more errors do not halt.
    rt2 = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)
    assert rt2.survivor.sv.halted is True  # halt survived construction
    rt2.survivor.manual_resume(actor="test")
    for _ in range(4):
        rt2.record_error("test")
    assert rt2.survivor.sv.halted is False
    rt2.record_ok()
    for _ in range(4):
        rt2.record_error("test")
    assert rt2.survivor.sv.halted is False
    _run(rt.stop())
    _run(rt2.stop())


def test_agent_errors_feed_survivor_counter(tmp_path):
    """An error counted by the orchestrator (agent.errors) is polled by
    the runtime after the next tick and lands in SURVIVOR's counter."""
    rt = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)
    rt._ticks_source = _flat_ticks(5)

    async def drive():
        await rt.orch.start()
        rt.orch.by_name["flow"].errors += 1  # as the orchestrator counts it
        for tick in rt._ticks_source:
            await rt._step_tick("BTCUSDT", tick)
        await rt.stop()
    _run(drive())
    assert rt.survivor.sv.error_count == 1


# ------------------------------------------------------- recorded replay
def _build_recording(path: Path, n_seconds: int = 130):
    """A deterministic JSONL recording from synthetic ticks: one
    BookUpdate + one Trade per second, plus a Funding event at t=80."""
    lines = []
    for tick in synthetic(1, n_seconds):
        book = BookUpdate(exchange="okx", symbol="BTCUSDT", ts=float(tick.ts),
                          ingest_ts=float(tick.ts),
                          bids=[list(l) for l in tick.bids],
                          asks=[list(l) for l in tick.asks],
                          is_snapshot=(tick.ts == 0))
        lines.append(json.dumps(book.to_dict()))
        tr = Trade(exchange="okx", symbol="BTCUSDT", ts=float(tick.ts) + 0.5,
                   ingest_ts=float(tick.ts) + 0.5, price=tick.mid,
                   qty=1.0, aggressor_sell=False, trade_id=f"t{tick.ts}")
        lines.append(json.dumps(tr.to_dict()))
        if tick.ts == 80:
            fd = Funding(exchange="okx", symbol="BTCUSDT", ts=80.5,
                         ingest_ts=80.5, rate=0.0001,
                         next_funding_ts=80.5 + 28800)
            lines.append(json.dumps(fd.to_dict()))
    path.write_text("\n".join(lines) + "\n")
    return path


def test_recorded_replay_determinism(tmp_path):
    rec = _build_recording(tmp_path / "rec.jsonl")
    assert len(list(replay_files([rec]))) == 130 * 2 + 1

    async def drive(state_dir):
        rt = PaperRuntime(mode="recorded", state_dir=state_dir,
                          warmup_labels=100, recording_paths=[rec])
        funding_q = rt.bus.subscribe(TOPIC_FUNDING, "probe")
        rep = await rt.run()
        return rt, rep, funding_q

    rt1, rep1, q1 = _run(drive(tmp_path / "run1"))
    rt2, rep2, q2 = _run(drive(tmp_path / "run2"))
    # The Funding event reached the bus with its real rate, in both runs.
    for q in (q1, q2):
        assert q.qsize() == 1
        msg = q.get_nowait().payload
        assert msg["rate"] == pytest.approx(0.0001)
        assert msg["symbol"] == "BTCUSDT"
    assert rep1["funding_events"] == 1
    assert rep1["last_funding_rate"] == pytest.approx(0.0001)
    # Same recording -> same ledger, twice (deterministic replay).
    for key in ("ticks", "events", "equity", "cash", "peak", "fees_paid",
                "funding_paid", "n_trades", "n_fills", "memory_rows"):
        assert rep1[key] == rep2[key], f"replay diverged on {key}"
    assert rep1["ledger"] == rep2["ledger"]
    assert rep1["fills"] == rep2["fills"]
    assert rep1["skill_table"] == rep2["skill_table"]
    assert rep1["ticks"] == 130
    assert rep1["events"] == 130 * 2 + 1


# ------------------------------------------------------- live recorder (canned adapters)
class _CannedAdapter(ExchangeAdapter):
    """A fake venue adapter yielding canned typed events, then ending
    (the StreamManager retries after backoff; the runtime stops on
    max_ticks first). No network anywhere."""

    name = "canned"
    market = "perp"

    def __init__(self, symbols, events):
        super().__init__(symbols)
        self._events = list(events)

    async def stream(self, symbol):
        for ev in self._events:
            if ev.symbol == symbol:
                yield ev


def test_live_recorder_with_canned_adapters(tmp_path):
    from data.feed import DataLayer

    events = []
    for tick in synthetic(1, 30):
        events.append(BookUpdate(
            exchange="canned", symbol="BTCUSDT", ts=float(tick.ts),
            ingest_ts=float(tick.ts), bids=[list(l) for l in tick.bids],
            asks=[list(l) for l in tick.asks], is_snapshot=(tick.ts == 0)))
        events.append(Trade(
            exchange="canned", symbol="BTCUSDT", ts=float(tick.ts) + 0.5,
            ingest_ts=float(tick.ts) + 0.5, price=tick.mid, qty=1.0,
            aggressor_sell=False, trade_id=f"t{tick.ts}"))
    layer = DataLayer(symbols=["BTCUSDT"],
                      adapters=[_CannedAdapter(["BTCUSDT"], events)],
                      raw_root=tmp_path / "raw")
    rt = PaperRuntime(mode="live", state_dir=tmp_path, warmup_labels=100,
                      data_layer=layer)
    rep = _run(rt.run(max_ticks=20))
    # The final LiveFeed flush emits one more complete tick after the
    # max_ticks cutoff, so the count is >= the cutoff, not exactly it.
    assert rep["ticks"] >= 20
    assert rep["mode"] == "live"
    raw_files = sorted((tmp_path / "raw").glob("*.jsonl*"))
    assert raw_files, "live mode recorded nothing to the raw store"
    recorded = list(replay_files(raw_files))
    assert len(recorded) >= 20
    assert all(type(e).__name__ in ("BookUpdate", "Trade")
               for e in recorded)
    # The recording is exactly what the engine saw (first events match).
    assert recorded[0].symbol == "BTCUSDT"


# ------------------------------------------------------- trust timescale (measured)
def test_trust_timescale_measurement():
    """MEASURED (SYNTHETIC, seed 1, warmup 100): the very_short head has
    genuine edge (skill_cal +0.11 at 20k ticks) but the trust gate
    (t>=2 on overlap-adjusted n_eff, window capped at 1000 labels ->
    n_eff <= 33.3) only fires sporadically — trusted at tick 18000,
    untrusted again at 20000. The gate is nearly unreachable on this
    edge and flaps; Stage 10 must re-tune it on real data. This test
    pins the measurement so a future change is visible, not silent."""
    mh = MultiHorizonLPI("BTCUSDT", warmup_labels=100)
    trusted_at = []
    for i, tick in enumerate(synthetic(1, 20000)):
        mh.step(tick)
        if (i + 1) % 2000 == 0:
            if mh.monitors["very_short"].trusted():
                trusted_at.append(i + 1)
    mon = mh.monitors["very_short"]
    assert mon.brier_skill()[2] > 0.0  # genuine edge, measured
    assert trusted_at, "head never trusted in 20k ticks"
    assert 20000 not in trusted_at  # flaps: trusted mid-run, not at end
