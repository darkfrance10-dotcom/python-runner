"""Stage 9 tests: learning from losses (Part 11).

- Classification rules, asserted as rules (not vibes): a clean 0.9-p
  loss is ``normal_loss``; slippage 5x expected / funding drag /
  partial fill / long queue wait is ``bad_execution``; a regime flip
  entry->exit is ``regime_change``; an overconfident bucket / OOD
  entry / misleading signals is ``bad_prediction``.
- Overconfidence detection (head stating 0.9 while realizing 0.5 in
  that bucket is flagged) and the monitoring aggregates.
- No size-up after losses: sizing after 3 consecutive losses is <=
  sizing before (equal — the multiplier is identically 1.0), and
  SURVIVOR refuses any multiplier > 1.
- Drift guard: a single extreme outcome cannot move a weight beyond
  the bound; the updater refuses in-flight labels.
- Demotion wiring: a persistently over-loss-rate head is demoted
  through the existing CalibrationMonitor path (via QUANT's
  loss-feedback handler); a weak report demotes nothing.
- Loss report contents (counts by class, worst losses, actions).
- End-to-end: synthetic run with injected losers -> LossAnalysis
  records produced, persisted across a simulated relay
  (stop/reload/continue — records intact).

No real network anywhere. Cwd-independent (tmp_path + Path(__file__)
only) and proxy-proof (conftest sanitizer). All market results are
SYNTHETIC (deterministic generator / hand-built books, planted edges)
and labeled as such.
"""
import asyncio
import json

import pytest

from core.agents.loss_learning import LossAgent
from core.agents.messages import (TOPIC_CONSENSUS, TOPIC_FILL,
                                  TOPIC_LOSS_FEEDBACK, TOPIC_MEMORY,
                                  TOPIC_MONITOR, TOPIC_SNAPSHOT,
                                  new_message)
from core.agents.quant import QuantAgent
from core.config import Config
from core.loss_analysis import (LossAnalyzer, LossMonitor, SafeUpdater,
                                build_daily_report, classify_loss,
                                render_text)
from core.monitoring import CalibrationMonitor
from core.paper_runtime import PaperRuntime
from core.sizing import size_position
from core.survivor import Survivor
from core.types import Tick
from data.state_store import StateStore


def _run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------ analyzer helpers
def _open_ctx(trade_id="t1", head="very_short", p=0.9, side=1,
              regime="ACTIVE", detector="liquidity_imbalance",
              features=None, evidence=None, entry_slip=1.0,
              expected_slip=2.0, qty=5.0, requested=6.0, open_ts=70,
              decision_ts=70, entry_price=100.025):
    return {"trade_id": trade_id, "symbol": "BTCUSDT", "side": side,
            "open_ts": open_ts, "entry_price": entry_price,
            "qty": qty, "requested_qty": requested,
            "entry_slippage_bps": entry_slip,
            "expected_slippage_bps": expected_slip,
            "decision_ts": decision_ts, "head": head, "p_stated": p,
            "calibration_state": {"trusted": True, "skill": 0.15},
            "regime_entry": regime,
            "features": features or {"imbalance": 0.0, "spread_bps": 1.0,
                                     "flow_ratio": 0.5},
            "evidence": evidence or [],
            "detector_type": detector, "funding_paid_at_open": 0.0}


def _close(pnl=-1.0, reason="stop", close_ts=72, exit_price=99.7,
           exit_slip=0.5, regime_exit="ACTIVE", funding_paid=0.0):
    return {"close_ts": close_ts, "exit_price": exit_price, "pnl": pnl,
            "reason": reason, "exit_slippage_bps": exit_slip,
            "regime_exit": regime_exit, "funding_paid": funding_paid}


def _losing_trade(analyzer, trade_id="t1", **kw):
    """Drive one losing trade through the analyzer; return the analysis."""
    close_kw = {k: kw.pop(k) for k in
                ("pnl", "reason", "close_ts", "exit_price", "exit_slip",
                 "regime_exit", "funding_paid") if k in kw}
    analyzer.note_open(_open_ctx(trade_id=trade_id, **kw))
    return analyzer.note_close(trade_id, _close(**close_kw))


# ------------------------------------------------------------ classification rules
def test_clean_high_p_loss_is_normal_loss():
    """The documented rule: a 0.9-p loss with in-distribution features,
    good execution and no regime flip is statistically expected ~10%
    of the time — it is NOT a model failure."""
    ev = {"pnl": -1.0, "entry_slippage_bps": 1.0, "exit_slippage_bps": 0.5,
          "expected_slippage_bps": 2.0, "funding_paid": 0.0,
          "filled_qty": 5.0, "requested_qty": 6.0, "queue_wait_ticks": 2,
          "regime_entry": "ACTIVE", "regime_exit": "ACTIVE",
          "overconfident": False, "ood": False, "misleading_signals": [],
          "p_stated": 0.9}
    cls, reasons = classify_loss(ev)
    assert cls == "normal_loss"
    assert "0.9" in reasons[0] or "expected" in reasons[0]

    an = LossAnalyzer()
    analysis = _losing_trade(an)
    assert analysis is not None
    assert analysis.primary_class == "normal_loss"
    assert analysis.head == "very_short"
    assert analysis.p_stated == pytest.approx(0.9)
    assert analysis.reason == "stop"
    assert analysis.pnl == pytest.approx(-1.0)


def test_slippage_5x_expected_is_bad_execution():
    ev = {"pnl": -1.0, "entry_slippage_bps": 10.0, "exit_slippage_bps": 0.5,
          "expected_slippage_bps": 2.0, "funding_paid": 0.0,
          "filled_qty": 5.0, "requested_qty": 6.0, "queue_wait_ticks": 1,
          "regime_entry": "ACTIVE", "regime_exit": "ACTIVE",
          "overconfident": False, "ood": False, "misleading_signals": [],
          "p_stated": 0.9}
    cls, reasons = classify_loss(ev)
    assert cls == "bad_execution"
    assert reasons[0].startswith("E1")

    an = LossAnalyzer()
    analysis = _losing_trade(an, entry_slip=10.0)
    assert analysis.primary_class == "bad_execution"
    assert analysis.execution["slippage_ratio"] == pytest.approx(5.0)


def test_regime_flip_is_regime_change():
    an = LossAnalyzer()
    analysis = _losing_trade(an, regime="ACTIVE", regime_exit="STRESSED")
    assert analysis.primary_class == "regime_change"
    assert analysis.regime_changed is True
    assert analysis.class_reasons[0].startswith("R1")


def test_funding_dragged_loser_is_bad_execution():
    # Funding paid (0.6) is 60% of the 1.0 loss -> E2.
    an = LossAnalyzer()
    analysis = _losing_trade(an, pnl=-1.0, funding_paid=0.6)
    assert analysis.primary_class == "bad_execution"
    assert any(r.startswith("E2") for r in analysis.class_reasons)
    assert analysis.execution["funding_share_of_loss"] == pytest.approx(0.6)


def test_partial_fill_shortfall_is_bad_execution():
    an = LossAnalyzer()
    analysis = _losing_trade(an, qty=2.0, requested=6.0)
    assert analysis.primary_class == "bad_execution"
    assert any(r.startswith("E3") for r in analysis.class_reasons)
    assert analysis.execution["partial_fill_ratio"] == pytest.approx(
        2.0 / 6.0, abs=1e-3)


def test_long_queue_wait_is_bad_execution():
    # Decision at ts 70, open fill at ts 100: 30 ticks waiting in the book.
    an = LossAnalyzer()
    analysis = _losing_trade(an, open_ts=100, close_ts=102)
    assert analysis.primary_class == "bad_execution"
    assert any(r.startswith("E4") for r in analysis.class_reasons)
    assert analysis.execution["queue_wait_ticks"] == pytest.approx(30.0)


def test_unknown_regime_flip_does_not_count():
    # Entry regime UNKNOWN: missing data, not a change -> normal loss.
    an = LossAnalyzer()
    analysis = _losing_trade(an, regime="UNKNOWN", regime_exit="ACTIVE")
    assert analysis.primary_class == "normal_loss"
    assert analysis.regime_changed is False


# ------------------------------------------------------------ overconfidence / OOD / misleading
def test_overconfident_bucket_is_bad_prediction():
    """Head states 0.9 in (very_short, ACTIVE, 0.9-1.0) but realizes
    0.5 over 20 matured outcomes -> the next loss is bad_prediction."""
    an = LossAnalyzer()
    for i in range(10):
        an.note_open(_open_ctx(trade_id=f"w{i}", p=0.9))
        assert an.note_close(f"w{i}", _close(pnl=1.0, reason="target")) is None
    for i in range(10):
        _losing_trade(an, trade_id=f"l{i}", p=0.9)
    analysis = _losing_trade(an, trade_id="final", p=0.9)
    assert analysis.primary_class == "bad_prediction"
    assert analysis.overconfident is True
    assert analysis.bucket["n"] == 21
    assert analysis.bucket["realized_freq"] == pytest.approx(10 / 21, abs=1e-3)
    assert any(r.startswith("P1") for r in analysis.class_reasons)


def test_ood_entry_is_bad_prediction():
    an = LossAnalyzer()
    # 10 prior entries with tight features (sd > 0 so z-scores exist).
    for i in range(10):
        an.note_open(_open_ctx(
            trade_id=f"p{i}",
            features={"imbalance": -0.05 + 0.01 * i, "spread_bps": 1.0,
                      "flow_ratio": 0.5}))
        an.note_close(f"p{i}", _close(pnl=1.0, reason="target"))
    analysis = _losing_trade(
        an, trade_id="ood",
        features={"imbalance": 0.9, "spread_bps": 1.0, "flow_ratio": 0.5})
    assert analysis.primary_class == "bad_prediction"
    assert analysis.ood is True
    assert analysis.ood_unknown is False
    assert any(f["feature"] == "imbalance" for f in analysis.ood_features)
    assert any(r.startswith("P2") for r in analysis.class_reasons)


def test_misleading_signal_is_bad_prediction():
    an = LossAnalyzer()
    # 5 winners where the "flow" contribution was ~0.1.
    for i in range(5):
        an.note_open(_open_ctx(
            trade_id=f"w{i}",
            evidence=[{"feature": "flow", "weight": 1.0,
                       "contribution": 0.1}]))
        an.note_close(f"w{i}", _close(pnl=1.0, reason="target"))
    analysis = _losing_trade(
        an, trade_id="loud",
        evidence=[{"feature": "flow", "weight": 1.0, "contribution": 0.5}])
    assert analysis.primary_class == "bad_prediction"
    assert analysis.misleading_signals
    assert analysis.misleading_signals[0]["feature"] == "flow"
    assert any(r.startswith("P3") for r in analysis.class_reasons)


def test_winning_close_produces_no_analysis_and_resets_streak():
    an = LossAnalyzer()
    _losing_trade(an, trade_id="l1")
    assert an.consecutive_losses == 1
    an.note_open(_open_ctx(trade_id="w1"))
    assert an.note_close("w1", _close(pnl=2.0, reason="target")) is None
    assert an.consecutive_losses == 0
    assert an.n_trades == 2 and an.n_losses == 1
    assert len(an.analyses) == 1


# ------------------------------------------------------------ monitoring aggregates
def test_overconfidence_detection_in_monitor():
    mon = LossMonitor()
    for _ in range(10):
        mon.ingest_outcome("very_short", "ACTIVE", "liquidity_imbalance",
                           0.9, won=True)
    for _ in range(10):
        mon.ingest_outcome("very_short", "ACTIVE", "liquidity_imbalance",
                           0.9, won=False)
    heads = mon.heads_exceeding_expectation()
    assert len(heads) == 1 and heads[0]["head"] == "very_short"
    assert heads[0]["loss_rate"] == pytest.approx(0.5)
    assert heads[0]["expected_loss_rate"] == pytest.approx(0.1)
    assert heads[0]["excess"] == pytest.approx(0.4)
    assert mon.demotion_candidates()[0]["head"] == "very_short"
    # A calibrated head (p=0.6, 12/20 wins -> loss rate 0.4 = expected)
    # is NOT flagged.
    for _ in range(12):
        mon.ingest_outcome("short", "ACTIVE", "liquidity_imbalance",
                           0.6, won=True)
    for _ in range(8):
        mon.ingest_outcome("short", "ACTIVE", "liquidity_imbalance",
                           0.6, won=False)
    assert all(h["head"] != "short" for h in mon.heads_exceeding_expectation())
    trend = mon.overconfidence_trend()
    assert trend[0]["head"] == "very_short"
    assert trend[0]["gap"] == pytest.approx(0.9 - 0.5)


def test_monitor_rates_need_all_trades_not_just_losses():
    """Loss rates are over ALL matured trades: 1 loss in 20 trades is
    a 0.05 loss rate, not 1.0."""
    mon = LossMonitor()
    an = LossAnalyzer()
    analysis = _losing_trade(an)
    mon.ingest_outcome("very_short", "ACTIVE", "liquidity_imbalance",
                       0.9, won=False)
    mon.ingest(analysis)
    for _ in range(19):
        mon.ingest_outcome("very_short", "ACTIVE", "liquidity_imbalance",
                           0.9, won=True)
    assert mon.head_rates()["very_short"]["loss_rate"] == pytest.approx(0.05)
    assert mon.head_rates()["very_short"]["n"] == 20


# ------------------------------------------------------------ safe online learning
def test_no_size_up_after_losses():
    # The multiplier is identically 1.0 whatever the streak.
    assert SafeUpdater.loss_multiplier(0) == 1.0
    assert SafeUpdater.loss_multiplier(3) == 1.0
    assert SafeUpdater.loss_multiplier(10) == 1.0
    assert SafeUpdater.loss_adjusted_risk_per_trade(0.005, 3) == pytest.approx(0.005)
    # Sizing after 3 consecutive losses == sizing before, all else equal.
    base = size_position(1000.0, 100.0, 0.25, risk_per_trade=0.005,
                         max_leverage=3.0, max_symbol_exposure=0.60,
                         max_total_exposure=1.50,
                         max_correlated_exposure=1.00, symbol="BTCUSDT")
    after = size_position(1000.0, 100.0, 0.25,
                          risk_per_trade=SafeUpdater.loss_adjusted_risk_per_trade(
                              0.005, 3),
                          max_leverage=3.0, max_symbol_exposure=0.60,
                          max_total_exposure=1.50,
                          max_correlated_exposure=1.00, symbol="BTCUSDT")
    assert after["qty"] == pytest.approx(base["qty"])
    assert after["qty"] <= base["qty"]
    # SURVIVOR: the loss multiplier path gives the same approval, and
    # any multiplier > 1 fails closed.
    sv = Survivor(Config())
    before = sv.check_order(1000.0, 1000.0, 100.0, "BTCUSDT")
    with_mult = sv.check_order(1000.0, 1000.0, 100.0, "BTCUSDT",
                               loss_multiplier=1.0)
    assert with_mult["qty"] == pytest.approx(before["qty"])
    assert with_mult["approved"] == before["approved"]
    with pytest.raises(ValueError):
        sv.check_order(1000.0, 1000.0, 100.0, "BTCUSDT", loss_multiplier=1.5)
    with pytest.raises(ValueError):
        sv.check_order(1000.0, 1000.0, 100.0, "BTCUSDT", loss_multiplier=0.0)


def test_drift_guard_bounds_single_extreme_outcome():
    up = SafeUpdater()
    applied, damped, drift = up.bounded_step(0.5)
    assert applied == pytest.approx(0.01) and damped and drift
    applied, damped, drift = up.bounded_step(0.03)
    assert applied == pytest.approx(0.01) and damped and not drift
    applied, damped, drift = up.bounded_step(0.005)
    assert applied == pytest.approx(0.005) and not damped and not drift
    # One extreme outcome (p=0.99, y=0): proposed -0.0495 is damped
    # to -0.01, never applied at full strength.
    rec = up.apply_outcome("very_short", 0.99, 0, resolved=True, ts=72.0)
    assert rec["proposed"] == pytest.approx(-0.0495)
    assert rec["applied"] == pytest.approx(-0.01)
    assert rec["damped"] is True and rec["drift_tripped"] is False
    assert up.offsets["very_short"] == pytest.approx(-0.01)
    assert len(up.events) == 1  # the damped step is logged


def test_updater_refuses_inflight_labels():
    up = SafeUpdater()
    with pytest.raises(ValueError):
        up.apply_outcome("very_short", 0.9, 0, resolved=False)
    assert up.offsets == {}
    # An open position (no close yet) drives no analysis and no update.
    an = LossAnalyzer()
    an.note_open(_open_ctx(trade_id="open"))
    assert an.analyses == []
    assert an.updater.offsets == {}
    assert an.n_trades == 0


# ------------------------------------------------------------ demotion wiring
def test_monitor_demote_is_the_single_path():
    mon = CalibrationMonitor(30)
    assert mon.status == "live"
    assert mon.demote("loss feedback: test") is True
    assert mon.status == "observe_only"
    assert mon.events[-1]["kind"] == "demoted"
    assert "loss feedback" in mon.events[-1]["reason"]
    assert mon.demote("again") is False  # idempotent


def test_demotion_wiring_via_loss_feedback():
    agent = QuantAgent(symbol="BTCUSDT")
    mon = agent.engine.monitors["very_short"]
    assert mon.status == "live"
    payload = {"head": "very_short", "loss_rate": 0.5,
               "expected_loss_rate": 0.1, "excess": 0.4, "n": 20,
               "reason": "loss rate 0.50 vs expected 0.10 over 20 trades"}
    _run(agent.on_message(new_message(
        "loss", TOPIC_LOSS_FEEDBACK, payload, ts=1.0)))
    assert mon.status == "observe_only"
    assert mon.events[-1]["kind"] == "demoted"
    assert "0.50" in mon.events[-1]["reason"]
    # A weak report (n below the bar) demotes nothing.
    agent2 = QuantAgent(symbol="BTCUSDT")
    weak = dict(payload, n=5, excess=0.4)
    _run(agent2.on_message(new_message(
        "loss", TOPIC_LOSS_FEEDBACK, weak, ts=1.0)))
    assert agent2.engine.monitors["very_short"].status == "live"
    # An unknown head demotes nothing and raises nothing.
    unknown = dict(payload, head="no_such_head")
    _run(agent2.on_message(new_message(
        "loss", TOPIC_LOSS_FEEDBACK, unknown, ts=1.0)))
    assert agent2.engine.monitors["very_short"].status == "live"


# ------------------------------------------------------------ persistence
def test_analyzer_persistence_roundtrip():
    an = LossAnalyzer()
    _losing_trade(an, trade_id="l1")
    _losing_trade(an, trade_id="l2", regime_exit="STRESSED")
    an.note_open(_open_ctx(trade_id="w1"))
    an.note_close("w1", _close(pnl=1.5, reason="target"))
    restored = LossAnalyzer.from_state(an.state_dict())
    assert [a.to_dict() for a in restored.analyses] == \
        [a.to_dict() for a in an.analyses]
    assert restored.consecutive_losses == an.consecutive_losses == 0
    assert restored.n_trades == 3 and restored.n_losses == 2
    assert restored.buckets == an.buckets
    assert restored.updater.offsets == an.updater.offsets


def test_loss_agent_persistence_via_state_store(tmp_path):
    store = StateStore(tmp_path / "state.db")

    def _fill(kind, **kw):
        d = {"symbol": "BTCUSDT", "ts": 71, "kind": kind, "side": 1,
             "qty": 5.0, "requested_qty": 6.0, "filled_qty": 5.0,
             "avg_price": 100.025, "price": 100.025,
             "slippage_bps": 2.5, "order_id": "ord-1"}
        d.update(kw)
        return d

    agent = LossAgent(store=store, name="paper")
    _run(agent.on_message(new_message(
        "radar", TOPIC_SNAPSHOT,
        {"symbol": "BTCUSDT", "ts": 70, "mid": 100.0,
         "bids": [(99.995, 5.0)], "asks": [(100.005, 5.0)],
         "buy_vol": 5.0, "sell_vol": 5.0}, ts=70.0)))
    _run(agent.on_message(new_message(
        "predictor", TOPIC_CONSENSUS,
        {"symbol": "BTCUSDT", "ts": 70, "tradeable": True,
         "direction": "UP", "p_up": 0.9, "chosen_horizon": "very_short"},
        ts=70.0)))
    _run(agent.on_message(new_message(
        "execution", TOPIC_FILL, _fill("open", ts=71), ts=71.0)))
    _run(agent.on_message(new_message(
        "execution", TOPIC_FILL,
        _fill("close", ts=72, pnl=-1.5, reason="stop", avg_price=99.7,
              price=99.7, slippage_bps=-0.5), ts=72.0)))
    assert len(agent.analyses) == 1
    assert agent.analyses[0].primary_class == "normal_loss"
    assert agent.consecutive_losses == 1
    agent.save()
    store.close()

    store2 = StateStore(tmp_path / "state.db")
    restored = LossAgent(store=store2, name="paper")
    assert [a.to_dict() for a in restored.analyses] == \
        [a.to_dict() for a in agent.analyses]
    assert restored.consecutive_losses == 1
    assert restored.size_multiplier() == 1.0
    store2.close()


# ------------------------------------------------------------ daily report
def test_loss_report_contents():
    an = LossAnalyzer()
    mon = LossMonitor()
    a1 = _losing_trade(an, trade_id="l1", pnl=-1.0, close_ts=5 * 86400 + 72)
    a2 = _losing_trade(an, trade_id="l2", pnl=-5.0, entry_slip=10.0,
                       close_ts=5 * 86400 + 80)
    a3 = _losing_trade(an, trade_id="l3", pnl=-2.0, regime_exit="STRESSED",
                       close_ts=5 * 86400 + 90)
    for a in (a1, a2, a3):
        mon.ingest(a)
        mon.ingest_outcome(a.head, a.regime_entry, a.detector_type,
                           a.p_stated, won=False)
    actions = [{"kind": "loss_feedback_sent",
                "detail": "head very_short: test", "day": 5}]
    rep = build_daily_report(5, [a1, a2, a3], monitor=mon, actions=actions)
    assert rep["kind"] == "loss.daily_report"
    assert rep["day"] == 5
    assert rep["n_losses"] == 3
    assert rep["total_loss"] == pytest.approx(-8.0)
    assert rep["counts_by_class"] == {"bad_prediction": 0, "bad_execution": 1,
                                      "regime_change": 1, "normal_loss": 1}
    # Worst losses present, worst first.
    assert [w["trade_id"] for w in rep["worst_losses"]] == ["l2", "l3", "l1"]
    assert rep["worst_losses"][0]["primary_class"] == "bad_execution"
    assert rep["actions_taken"] == actions
    assert rep["data_provenance"] == "synthetic"
    text = render_text(rep)
    assert "LOSS REPORT" in text and "bad_execution=1" in text
    assert "l2" in text


# ------------------------------------------------------------ end-to-end (SYNTHETIC)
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
    return {"symbol": "BTCUSDT", "ts": ts,
            "heads": {"very_short": {"monitor": {
                "trusted": True, "skill": 0.15, "n": 500, "status": "live",
                "skill_by_regime": {}}}}}


def _friendly_memory(ts=70):
    return {"symbol": "BTCUSDT", "ts": ts, "features": [0.0] * 6,
            "n_neighbours": 20, "base_rate": 0.6, "k": 20}


def _gen_with_injections(ticks, rt, inject):
    """Same injected-consensus pattern as the Stage 8 lifecycle test:
    the real QUANT path is UNTRUSTED on the synthetic edge (AUDIT
    §14.7), so the harness injects the trust state and the lifecycle /
    loss learning is what is under test — not the trust gate."""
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


def _losing_ticks():
    """Flat 0..69, planted imbalance at 70, thin ask at 71 (partial
    fill 5.0/6.0 @ 100.025), price FALLS to the stop at 72."""
    ticks = [_tick(ts) for ts in range(70)]
    ticks.append(_tick(70, bid_q=9.0, ask_q=1.0, buy=50.0, sell=5.0))
    ticks.append(_tick(71, ask_q=1.0))
    ticks.append(_tick(72, mid=99.7))  # best bid 99.695 <= stop 99.775
    ticks.extend(_tick(ts, mid=99.7) for ts in range(73, 80))
    return ticks


def _inject(rt):
    return {70: [(TOPIC_MONITOR, _trusted_monitor(70)),
                 (TOPIC_MEMORY, _friendly_memory(70)),
                 (TOPIC_CONSENSUS, _consensus(70))]}


def test_e2e_injected_loser_produces_loss_analysis(tmp_path):
    ticks = _losing_ticks()
    rt = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)
    rt._ticks_source = _gen_with_injections(ticks, rt, _inject(rt))
    rep = _run(rt.run())
    assert rep["n_trades"] == 1
    trade = rep["ledger"][0]
    assert trade["reason"] == "stop"
    assert trade["pnl"] < 0  # a realized losing trade
    loss = rep["loss_analysis"]
    assert loss["n_trades"] == 1
    assert loss["n_losses"] == 1
    assert loss["consecutive_losses"] == 1
    assert loss["size_multiplier"] == 1.0
    assert loss["counts_by_class"]["normal_loss"] == 1
    assert loss["counts_by_class"]["bad_execution"] == 0
    assert loss["counts_by_class"]["regime_change"] == 0
    assert loss["counts_by_class"]["bad_prediction"] == 0
    worst = loss["worst_losses"][0]
    assert worst["primary_class"] == "normal_loss"
    assert worst["head"] == "very_short"
    assert worst["p_stated"] == pytest.approx(0.9)
    assert worst["reason"] == "stop"
    assert worst["pnl"] == pytest.approx(trade["pnl"], abs=1e-3)
    assert worst["regime_entry"] == "UNKNOWN"  # regime not warmed on 80 ticks
    day_rep = loss["current_day_report"]
    assert day_rep is not None
    assert day_rep["n_losses"] == 1
    assert day_rep["counts_by_class"]["normal_loss"] == 1


def test_e2e_loss_records_survive_relay(tmp_path):
    """Stop after the open (tick 71), reload on the same state dir,
    continue: the loss analysis produced at tick 72 is identical to
    the uninterrupted run's, and the entry context survived the relay."""
    ticks = _losing_ticks()

    full_dir = tmp_path / "full"
    rt_full = PaperRuntime(mode="ticks", state_dir=full_dir, warmup_labels=100)
    rt_full._ticks_source = _gen_with_injections(ticks, rt_full,
                                                 _inject(rt_full))
    rep_full = _run(rt_full.run())
    assert rep_full["loss_analysis"]["n_losses"] == 1

    relay_dir = tmp_path / "relay"
    rt_a = PaperRuntime(mode="ticks", state_dir=relay_dir, warmup_labels=100)
    rt_a._ticks_source = _gen_with_injections(ticks[:72], rt_a, _inject(rt_a))
    rep_a = _run(rt_a.run())
    assert rep_a["n_trades"] == 0  # position open, not closed yet
    assert rep_a["loss_analysis"]["n_losses"] == 0
    assert rep_a["position"] is not None

    rt_b = PaperRuntime(mode="ticks", state_dir=relay_dir, warmup_labels=100)
    rt_b._ticks_source = ticks[72:]
    rep_b = _run(rt_b.run())
    assert rep_b["n_trades"] == 1
    assert rep_b["ledger"][0]["reason"] == "stop"
    loss_b = rep_b["loss_analysis"]
    loss_full = rep_full["loss_analysis"]
    assert loss_b["n_losses"] == 1
    assert loss_b["consecutive_losses"] == 1
    assert [a for a in loss_b["worst_losses"]] == \
        [a for a in loss_full["worst_losses"]]
    assert loss_b["counts_by_class"] == loss_full["counts_by_class"]
    # The relayed run's ledger matches the uninterrupted run's too.
    assert rep_b["ledger"] == rep_full["ledger"]
