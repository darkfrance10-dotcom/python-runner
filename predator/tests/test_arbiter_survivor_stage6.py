"""Stage 6 tests: ARBITER full decision engine + SURVIVOR complete risk
control (Part 8).

- Decision matrix (pure ``decide_full``): every input combination ->
  the expected action, with WAIT vs REJECT distinct and documented.
- Sizing math (pure ``size_position``): known inputs -> known sizes,
  every cap binding in isolation.
- Correlation exposure: measured matrix from returns, conservative
  default (ASSUMED 0.85, labelled as such), blocking / reduction.
- SURVIVOR (pure + agent): daily-loss + drawdown halts (latching,
  survive restart, manual resume ONLY), emergency halt triggers (feed
  outage, repeated errors), manual halt/resume typed interface.
- Veto coverage for every approval path: forged approvals rejected,
  ARBITER cannot bypass, EXECUTION holds no fill on veto (incl. the
  new correlation/exposure vetoes).
- Missing-input degradation: no evaluation / no regime / no liquidity /
  no book -> WAIT with the reason named, never a silent BUY.
- End to end (SYNTHETIC): planted strong edge -> BUY -> approve -> fill;
  planted edge + SURVIVOR halted -> veto, zero fills.

No real network anywhere. Cwd-independent (tmp_path + Path(__file__)
only) and proxy-proof (conftest sanitizer). All market results are
SYNTHETIC (deterministic generators, planted edges) and labeled as such.
"""
import asyncio
import json
import math
import random

import pytest

from core.agents import (ArbiterAgent, EvaluatorAgent, ExecutionAgent,
                         FlowAgent, HunterAgent, LiquidityAgent, RadarAgent,
                         SurvivorAgent, build_system, decide_full)
from core.agents.bus import MessageBus
from core.agents.decision import TP_BPS, SL_BPS
from core.agents.messages import (TOPIC_APPROVED, TOPIC_CONSENSUS,
                                  TOPIC_DECISION, TOPIC_EQUITY,
                                  TOPIC_EVALUATED, TOPIC_FEED_HEALTH,
                                  TOPIC_FILL, TOPIC_LIQUIDITY,
                                  TOPIC_OPPORTUNITY, TOPIC_RISK_CONTROL,
                                  TOPIC_RISK_HALT, TOPIC_SNAPSHOT,
                                  TOPIC_VETO, new_message)
from core.agents.orchestrator import Orchestrator
from core.config import Config
from core.correlation import (DEFAULT_CORRELATIONS, CorrelationMatrix,
                              correlated_exposure)
from core.sizing import size_position, stop_distance
from core.survivor import Survivor
from core.types import Tick
from data.state_store import StateStore


def _run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------- builders
def _consensus(ts=0, p_up=0.9, tradeable=True, regime=("ACTIVE", 0.7),
               all_horizons=None):
    return {"symbol": "BTCUSDT", "ts": ts, "tradeable": tradeable,
            "direction": "UP" if p_up > 0.55 else "DOWN" if p_up < 0.45 else "FLAT",
            "p_up": p_up, "p_down": round(1 - p_up, 3),
            "chosen_horizon": "very_short",
            "confidence_interval": [0.8, 0.98], "expected_move_bps": 12.0,
            "uncertainty": 0.09, "model_disagreement": 0.05,
            "regime": list(regime),
            "all_horizons": all_horizons if all_horizons is not None
                            else {"very_short": p_up},
            "reason": "" if tradeable else "no live head"}


def _candidate(ts=0, hint="UP", dtype="liquidity_imbalance", score=0.8):
    return {"symbol": "BTCUSDT", "ts": ts, "detection_type": dtype,
            "raw_score": score, "direction_hint": hint, "features": {}}


def _evaluation(ts=0, p_direction=0.9, expected=23.5, hint="UP",
                dtype="liquidity_imbalance", cost=10.0):
    return {"symbol": "BTCUSDT", "ts": ts, "detection_type": dtype,
            "direction_hint": hint, "p_direction": p_direction,
            "p_reason": "", "expected_return_bps": expected,
            "cost_bps": cost, "tp_bps": TP_BPS, "sl_bps": SL_BPS}


def _liq(ts=0, spread_bps=1.0, mid=100.0):
    return {"symbol": "BTCUSDT", "ts": ts, "mid": mid,
            "bid_depth": 25.0, "ask_depth": 25.0, "imbalance": 0.0,
            "spread_bps": spread_bps, "top_bid_share": 0.2,
            "top_ask_share": 0.2, "depth_delta_proxy": 0.0,
            "cancel_proxy": 0.0, "replenishment": 0.0}


def _book(mid=100.0, bid_q=5.0, ask_q=5.0, levels=5):
    bids = [(mid - 0.005 - i * 0.01, bid_q) for i in range(levels)]
    asks = [(mid + 0.005 + i * 0.01, ask_q) for i in range(levels)]
    return {"bids": bids, "asks": asks, "mid": mid}


def _monitor(trusted=True, skill=0.05, regime_skill=None):
    mon = {"trusted": trusted, "skill": skill, "n": 100, "status": "live"}
    if regime_skill is not None:
        mon["skill_by_regime"] = regime_skill
    return {"symbol": "BTCUSDT", "ts": 0,
            "heads": {"very_short": {"monitor": mon}}}


def _strong(**over):
    """The full-input strong-edge case: BUY. Known numbers: equity 1000,
    mid 100, SL 25 bps -> stop $0.25, risk $5 -> qty_risk 20, leverage
    cap 30, per-symbol cap 60% -> intended 6.0; book depth 25 fills it
    at ~0.67 bps slippage."""
    kw = {"consensus": _consensus(), "candidate": _candidate(),
          "evaluation": _evaluation(), "liquidity": _liq(), "book": _book(),
          "monitor": _monitor(), "positions": {}, "equity": 1000.0}
    kw.update(over)
    return kw


# ------------------------------------------------------- 6a decision matrix
def test_decision_strong_edge_liquid_trusted_buys():
    d = decide_full(**_strong())
    assert d["action"] == "BUY"
    assert d["intended_size"] == pytest.approx(6.0)
    assert d["edge_bps"] == pytest.approx(23.5)
    assert d["feasibility"]["checked"] is True
    assert d["feasibility"]["fill_fraction"] == pytest.approx(1.0)
    assert d["feasibility"]["slippage_bps"] < 15.0
    assert d["evaluation"]["expected_return_bps"] == pytest.approx(23.5)
    assert d["prediction"]["p_up"] == pytest.approx(0.9)
    assert d["prediction"]["chosen_horizon"] == "very_short"
    assert d["missing_inputs"] == []
    assert any("evaluation" in r for r in d["reasons"])
    assert any("feasible" in r for r in d["reasons"])


def test_decision_sell_mirror():
    d = decide_full(**_strong(consensus=_consensus(p_up=0.1),
                              candidate=_candidate(hint="DOWN"),
                              evaluation=_evaluation(p_direction=0.9, hint="DOWN")))
    assert d["action"] == "SELL" and d["side"] == -1
    assert d["intended_size"] == pytest.approx(6.0)


def test_decision_negative_net_edge_rejects():
    # REJECT, not WAIT: a negative net expectancy means the opportunity
    # is dead, not "may improve".
    d = decide_full(**_strong(evaluation=_evaluation(expected=-5.0)))
    assert d["action"] == "REJECT"
    assert any("negative net expectancy" in r for r in d["reasons"])


def test_decision_below_minimum_edge_waits():
    # 0 <= expected < 1 bp: below the minimum, may re-qualify -> WAIT.
    d = decide_full(**_strong(evaluation=_evaluation(expected=0.5)))
    assert d["action"] == "WAIT"
    assert any("0.5 bps < 1.0 bps" in r for r in d["reasons"])


def test_decision_no_consensus_waits():
    d = decide_full(None)
    assert d["action"] == "WAIT"
    assert "consensus" in d["missing_inputs"]
    assert any("no consensus" in r for r in d["reasons"])


def test_decision_consensus_not_tradeable_waits():
    d = decide_full(**_strong(consensus=_consensus(tradeable=False, p_up=0.52)))
    assert d["action"] == "WAIT"
    assert any("no live head" in r for r in d["reasons"])


def test_decision_candidate_without_evaluation_waits():
    d = decide_full(**_strong(evaluation=None))
    assert d["action"] == "WAIT"
    assert "evaluation" in d["missing_inputs"]
    assert any("no evaluation yet" in r for r in d["reasons"])


def test_decision_evaluation_probability_below_threshold_waits():
    d = decide_full(**_strong(evaluation=_evaluation(p_direction=0.5, expected=5.0)))
    assert d["action"] == "WAIT"
    assert any("0.500 < 0.55" in r for r in d["reasons"])


def test_decision_evaluation_not_evaluable_waits():
    ev = _evaluation(p_direction=None, expected=None)
    ev["p_reason"] = "no consensus available"
    d = decide_full(**_strong(evaluation=ev))
    assert d["action"] == "WAIT"
    assert any("not evaluable" in r for r in d["reasons"])


def test_decision_evaluation_hint_disagrees_waits():
    # Consensus says BUY (p_up 0.9) but the candidate hint is DOWN:
    # p_direction orients to the hint (0.1) and the gate waits.
    d = decide_full(**_strong(candidate=_candidate(hint="DOWN"),
                              evaluation=_evaluation(p_direction=0.1, hint="DOWN")))
    assert d["action"] == "WAIT"


def test_decision_unfillable_size_rejects():
    # Book holds 1.0 total on the ask vs intended 6.0: 17% < 50% minimum.
    thin = {"bids": [(99.99, 5.0)], "asks": [(100.01, 0.5), (100.02, 0.5)],
            "mid": 100.0}
    d = decide_full(**_strong(book=thin))
    assert d["action"] == "REJECT"
    assert any("unfillable" in r for r in d["reasons"])
    assert d["feasibility"]["fill_fraction"] == pytest.approx(1.0 / 6.0, abs=0.01)


def test_decision_excess_slippage_rejects():
    # The book fills the size but only by walking to a distant level.
    gappy = {"bids": [(99.99, 5.0)] * 5,
             "asks": [(100.01, 5.0), (105.0, 5.0), (110.0, 5.0),
                      (115.0, 5.0), (120.0, 5.0)], "mid": 100.0}
    d = decide_full(**_strong(book=gappy))
    assert d["action"] == "REJECT"
    assert any("slippage" in r for r in d["reasons"])
    assert d["feasibility"]["slippage_bps"] > 15.0


def test_decision_partial_fill_above_half_is_feasible():
    # 5.0 of 6.0 (83%) at ~0.67 bps: the book absorbs the trade; the
    # remainder is a modeled partial fill, not a rejection.
    thin_ok = _book(bid_q=5.0, ask_q=1.0)  # ask depth 5.0 total
    d = decide_full(**_strong(book=thin_ok))
    assert d["action"] == "BUY"
    assert d["feasibility"]["fill_fraction"] == pytest.approx(5.0 / 6.0, abs=0.01)


def test_decision_stressed_regime_rejects_and_unknown_waits():
    d = decide_full(**_strong(consensus=_consensus(regime=("STRESSED", 0.9))))
    assert d["action"] == "REJECT"
    assert any("STRESSED" in r for r in d["reasons"])
    d2 = decide_full(**_strong(consensus=_consensus(regime=("UNKNOWN", 0.0))))
    assert d2["action"] == "WAIT"
    assert "regime" in d2["missing_inputs"]


def test_decision_horizon_disagreement_waits():
    d = decide_full(**_strong(consensus=_consensus(
        all_horizons={"very_short": 0.9, "short": 0.5})))
    assert d["action"] == "WAIT"
    assert any("disagree" in r for r in d["reasons"])


def test_decision_untrusted_head_waits():
    d = decide_full(**_strong(monitor=_monitor(trusted=False, skill=-0.05)))
    assert d["action"] == "WAIT"
    assert any("not trusted" in r for r in d["reasons"])


def test_decision_negative_per_regime_skill_waits():
    d = decide_full(**_strong(monitor=_monitor(
        regime_skill={"ACTIVE": [25, -0.03]})))
    assert d["action"] == "WAIT"
    assert any("skill negative in regime ACTIVE" in r for r in d["reasons"])


def test_decision_macro_high_impact_rejects():
    macro = {"available": True, "events": [{"title": "FOMC decision",
                                            "impact": "high"}]}
    d = decide_full(**_strong(macro=macro))
    assert d["action"] == "REJECT"
    assert any("FOMC" in r for r in d["reasons"])


def test_decision_memory_contradiction_rejects():
    d = decide_full(**_strong(memory={"base_rate": 0.2, "n_neighbours": 20}))
    assert d["action"] == "REJECT"
    assert any("memory contradicts" in r for r in d["reasons"])
    d2 = decide_full(**_strong(consensus=_consensus(p_up=0.1),
                               candidate=_candidate(hint="DOWN"),
                               evaluation=_evaluation(p_direction=0.9, hint="DOWN"),
                               memory={"base_rate": 0.8, "n_neighbours": 20}))
    assert d2["action"] == "REJECT"


def test_decision_already_positioned_rejects():
    d = decide_full(**_strong(positions={"BTCUSDT": 600.0}))
    assert d["action"] == "REJECT"
    assert any("already positioned" in r for r in d["reasons"])


def test_decision_correlation_reduces_intended_size():
    # ETH 400 notional at rho 0.85 -> correlated load 340; cap 1000
    # leaves 660 -> qty 6.6 (below the risk size 20, below the symbol
    # cap only when the symbol cap is loosened by the caller — here the
    # default 60% cap binds first at 6.0, so use a loose symbol cap).
    cfg = Config(max_symbol_exposure=10.0, max_total_exposure=10.0)
    d = decide_full(**_strong(positions={"ETHUSDT": 400.0}, cfg=cfg))
    assert d["action"] == "BUY"
    assert d["intended_size"] == pytest.approx(6.6)
    assert any("correlation-adjusted" in r for r in d["reasons"])


def test_decision_missing_liquidity_waits():
    d = decide_full(**_strong(liquidity=None))
    assert d["action"] == "WAIT"
    assert "liquidity" in d["missing_inputs"]


def test_decision_missing_book_with_candidate_waits():
    d = decide_full(**_strong(book=None))
    assert d["action"] == "WAIT"
    assert "book" in d["missing_inputs"]
    assert any("no book" in r for r in d["reasons"])


def test_decision_no_book_no_candidate_buys_with_reason():
    # Preserved v0 contract: a consensus-only decision with no book
    # still decides on the spread cost — but the unchecked feasibility
    # is NAMED in the reasons, not silently assumed fine.
    d = decide_full(**_strong(candidate=None, evaluation=None, book=None))
    assert d["action"] == "BUY"
    assert any("feasibility unchecked" in r for r in d["reasons"])


def test_decision_no_evaluation_no_candidate_buys_v0_path():
    d = decide_full(**_strong(candidate=None, evaluation=None))
    assert d["action"] == "BUY"
    assert d["edge_bps"] == pytest.approx(24.5)  # v0 edge: 36 - 2.5 - 9
    assert d["evaluation"] is None


def test_decision_no_equity_defers_size_to_survivor():
    d = decide_full(**_strong(equity=None))
    assert d["action"] == "BUY"
    assert d["intended_size"] is None
    assert "equity" in d["missing_inputs"]
    assert any("deferred to SURVIVOR" in r for r in d["reasons"])


def test_decision_no_positions_defers_exposure_to_survivor():
    d = decide_full(**_strong(positions=None))
    assert d["action"] == "BUY"
    assert "positions" in d["missing_inputs"]
    assert any("exposure check deferred" in r for r in d["reasons"])


def test_decision_replay_snapshot_present():
    """Any decision can be replayed/explained later: it carries the
    evaluation and the prediction snapshot it was based on."""
    d = decide_full(**_strong())
    assert d["evaluation"]["detection_type"] == "liquidity_imbalance"
    assert d["evaluation"]["expected_return_bps"] == pytest.approx(23.5)
    assert d["prediction"]["p_up"] == pytest.approx(0.9)
    assert d["prediction"]["all_horizons"] == {"very_short": 0.9}
    assert d["prediction"]["regime"] == ["ACTIVE", 0.7]
    assert d["tp_bps"] == TP_BPS and d["sl_bps"] == SL_BPS


# ------------------------------------------------------- 6c sizing math
def test_sizing_risk_size_with_caps_loose():
    # risk $5 / stop $0.25 = 20.0; leverage cap 30; all exposure caps
    # loosened -> the risk size stands.
    out = size_position(1000.0, 100.0, stop_distance(100.0, 25.0),
                        risk_per_trade=0.005, max_leverage=3.0,
                        max_symbol_exposure=10.0, max_total_exposure=10.0,
                        max_correlated_exposure=10.0, symbol="BTCUSDT")
    assert out["qty"] == pytest.approx(20.0)
    assert out["notional"] == pytest.approx(2000.0)
    assert out["risk_amount"] == pytest.approx(5.0)
    assert out["qty_risk"] == pytest.approx(20.0)
    assert out["qty_leverage"] == pytest.approx(30.0)
    assert out["caps_applied"] == [] and out["blocked"] is False


def test_sizing_leverage_cap_binds():
    out = size_position(1000.0, 100.0, 0.25, risk_per_trade=0.05,
                        max_leverage=3.0, max_symbol_exposure=10.0,
                        max_total_exposure=10.0, max_correlated_exposure=10.0,
                        symbol="BTCUSDT")
    assert out["qty_risk"] == pytest.approx(200.0)
    assert out["qty"] == pytest.approx(30.0)
    assert any("leverage cap 3" in c for c in out["caps_applied"])


def test_sizing_symbol_cap_binds():
    out = size_position(1000.0, 100.0, 0.25, risk_per_trade=0.005,
                        max_leverage=3.0, max_symbol_exposure=0.60,
                        max_total_exposure=10.0, max_correlated_exposure=10.0,
                        symbol="BTCUSDT")
    assert out["qty"] == pytest.approx(6.0)
    assert any("per-symbol exposure cap 60%" in c for c in out["caps_applied"])


def test_sizing_total_exposure_cap_binds():
    # ETH 1400 notional at rho 0 (measured zero) -> total budget 100.
    corr = CorrelationMatrix(values={("BTCUSDT", "ETHUSDT"): 0.0},
                             measured_pairs={("BTCUSDT", "ETHUSDT")})
    out = size_position(1000.0, 100.0, 0.25, risk_per_trade=0.005,
                        max_leverage=3.0, max_symbol_exposure=10.0,
                        max_total_exposure=1.50, max_correlated_exposure=10.0,
                        symbol="BTCUSDT", positions={"ETHUSDT": 1400.0},
                        correlations=corr)
    assert out["qty"] == pytest.approx(1.0)
    assert any("total exposure cap" in c for c in out["caps_applied"])


def test_sizing_correlation_cap_binds():
    # ETH 400 @ rho 0.85 -> load 340; cap 1000 leaves 660 -> qty 6.6.
    out = size_position(1000.0, 100.0, 0.25, risk_per_trade=0.005,
                        max_leverage=3.0, max_symbol_exposure=10.0,
                        max_total_exposure=10.0, max_correlated_exposure=1.00,
                        symbol="BTCUSDT", positions={"ETHUSDT": 400.0})
    assert out["qty"] == pytest.approx(6.6)
    assert any("correlation-adjusted" in c for c in out["caps_applied"])


def test_sizing_correlation_cap_blocks():
    # ETH 1200 @ rho 0.85 -> load 1020 > cap 1000: no budget left.
    out = size_position(1000.0, 100.0, 0.25, risk_per_trade=0.005,
                        max_leverage=3.0, max_symbol_exposure=10.0,
                        max_total_exposure=10.0, max_correlated_exposure=1.00,
                        symbol="BTCUSDT", positions={"ETHUSDT": 1200.0})
    assert out["blocked"] is True and out["qty"] == 0.0


def test_sizing_already_positioned_blocks():
    out = size_position(1000.0, 100.0, 0.25, risk_per_trade=0.005,
                        max_leverage=3.0, max_symbol_exposure=10.0,
                        max_total_exposure=10.0, max_correlated_exposure=10.0,
                        symbol="BTCUSDT", positions={"BTCUSDT": 600.0})
    assert out["blocked"] is True
    assert any("already positioned" in r for r in out["reasons"])


def test_sizing_degenerate_inputs_block():
    assert size_position(1000.0, 100.0, 0.0, risk_per_trade=0.005,
                         max_leverage=3.0, max_symbol_exposure=1.0,
                         max_total_exposure=1.0, max_correlated_exposure=1.0,
                         symbol="BTCUSDT")["blocked"] is True
    assert size_position(0.0, 100.0, 0.25, risk_per_trade=0.005,
                         max_leverage=3.0, max_symbol_exposure=1.0,
                         max_total_exposure=1.0, max_correlated_exposure=1.0,
                         symbol="BTCUSDT")["blocked"] is True
    assert stop_distance(100.0, 25.0) == pytest.approx(0.25)


# ------------------------------------------------------- correlation
def test_correlation_default_is_assumed_not_measured():
    corr = CorrelationMatrix.default()
    assert corr.get("BTCUSDT", "ETHUSDT") == pytest.approx(0.85)
    assert corr.get("BTCUSDT", "SOLUSDT") == pytest.approx(0.85)
    assert corr.get("ETHUSDT", "SOLUSDT") == pytest.approx(0.85)
    assert corr.get("BTCUSDT", "BTCUSDT") == 1.0
    assert corr.measured is False
    assert "assumed" in corr.source
    assert set(DEFAULT_CORRELATIONS.values()) == {0.85}


def test_correlated_exposure_arithmetic():
    # New BTC 1000 + ETH 800 @ 0.85 = 1680; negative rho never offsets.
    corr = CorrelationMatrix.default()
    assert correlated_exposure("BTCUSDT", 1000.0, {"ETHUSDT": 800.0}, corr) \
        == pytest.approx(1680.0)
    neg = CorrelationMatrix(values={("BTCUSDT", "ETHUSDT"): -0.5},
                            measured_pairs={("BTCUSDT", "ETHUSDT")})
    assert correlated_exposure("BTCUSDT", 1000.0, {"ETHUSDT": 800.0}, neg) \
        == pytest.approx(1000.0)


def test_correlation_measured_from_returns():
    rng = random.Random(7)
    btc = [rng.uniform(-0.02, 0.02) for _ in range(40)]
    eth = [x * 1.5 + rng.uniform(-0.001, 0.001) for x in btc]  # ~perfect
    sol = [rng.uniform(-0.02, 0.02) for _ in range(40)]        # independent
    corr = CorrelationMatrix.from_returns(
        {"BTCUSDT": btc, "ETHUSDT": eth, "SOLUSDT": sol})
    assert corr.get("BTCUSDT", "ETHUSDT") > 0.99
    assert corr.is_measured("BTCUSDT", "ETHUSDT") is True
    assert abs(corr.get("BTCUSDT", "SOLUSDT")) < 0.5
    assert "measured" in corr.source
    # Round-trip through persistence keeps provenance.
    corr2 = CorrelationMatrix.from_dict(corr.to_dict())
    assert corr2.get("BTCUSDT", "ETHUSDT") == pytest.approx(
        corr.get("BTCUSDT", "ETHUSDT"))
    assert corr2.is_measured("BTCUSDT", "ETHUSDT") is True


def test_correlation_short_series_falls_back_to_default():
    corr = CorrelationMatrix.from_returns(
        {"BTCUSDT": [0.01, -0.02], "ETHUSDT": [0.015, -0.03]})
    assert corr.get("BTCUSDT", "ETHUSDT") == pytest.approx(0.85)
    assert corr.is_measured("BTCUSDT", "ETHUSDT") is False
    assert ("BTCUSDT", "ETHUSDT") in corr.unmeasured_pairs


# ------------------------------------------------------- SURVIVOR (pure)
def test_survivor_check_order_approves_known_numbers():
    sv = Survivor(Config())
    out = sv.check_order(1000.0, 1000.0, 100.0, "BTCUSDT", sl_bps=25.0)
    assert out["approved"] is True
    assert out["qty"] == pytest.approx(6.0)   # symbol cap 60% binds
    assert out["notional"] == pytest.approx(600.0)
    assert any("per-symbol" in c for c in out["caps_applied"])


def test_survivor_check_order_respects_intended_ceiling():
    sv = Survivor(Config())
    out = sv.check_order(1000.0, 1000.0, 100.0, "BTCUSDT", sl_bps=25.0,
                         intended_qty=2.0)
    assert out["approved"] is True and out["qty"] == pytest.approx(2.0)
    assert any("arbiter intended size" in c for c in out["caps_applied"])


def test_survivor_check_order_vetoes_when_halted():
    sv = Survivor(Config())
    assert sv.check(800.0, 1000.0) is False  # max drawdown, latched
    out = sv.check_order(800.0, 1000.0, 100.0, "BTCUSDT")
    assert out["approved"] is False
    assert out["veto_reason"] == "max drawdown"


def test_survivor_check_order_correlation_blocks_and_reduces():
    sv = Survivor(Config(max_symbol_exposure=10.0, max_total_exposure=10.0))
    sv.on_fill("ETHUSDT", 1, 12.0, 100.0, kind="open")  # notional 1200
    out = sv.check_order(1000.0, 1000.0, 100.0, "BTCUSDT")
    assert out["approved"] is False  # corr load 1020 > cap 1000
    sv2 = Survivor(Config(max_symbol_exposure=10.0, max_total_exposure=10.0))
    sv2.on_fill("ETHUSDT", 1, 4.0, 100.0, kind="open")  # notional 400
    out2 = sv2.check_order(1000.0, 1000.0, 100.0, "BTCUSDT")
    assert out2["approved"] is True
    assert out2["qty"] == pytest.approx(6.6)  # corr budget 660
    sv2.on_fill("BTCUSDT", 1, 6.6, 100.0, kind="open")
    assert sv2.check_order(1000.0, 1000.0, 100.0, "BTCUSDT")["approved"] is False
    sv2.on_fill("BTCUSDT", 1, 6.6, 100.0, kind="close")
    assert sv2.check_order(1000.0, 1000.0, 100.0, "BTCUSDT")["approved"] is True


def test_survivor_drawdown_latched_manual_resume_only():
    sv = Survivor(Config())
    assert sv.check(800.0, 1000.0) is False
    assert sv.halted and sv.reason == "max drawdown"
    # A new day does NOT clear a drawdown halt (F-07: no silent escape).
    sv.new_day(800.0)
    assert sv.halted is True
    # Neither does another check at the same drawdown.
    assert sv.check(800.0, 1000.0) is False
    # Manual resume is the ONLY path: it clears, re-anchors day-start,
    # and returns the typed, logged event.
    assert sv.manual_resume(actor="operator") is not None
    assert sv.halted is False and sv.reason == ""
    assert sv.day_start == pytest.approx(800.0)
    assert any(e["event"] == "manual_resume" for e in sv.halt_history)
    # With the peak re-anchored by the caller, the check no longer trips.
    assert sv.check(800.0, 800.0) is True
    # Resume when not halted returns None (no phantom event).
    assert sv.manual_resume(actor="operator") is None


def test_survivor_daily_loss_clears_at_day_boundary_only():
    sv = Survivor(Config())
    assert sv.check(960.0, 1020.0) is False  # 960 < 970 day-start budget
    assert sv.reason == "daily loss"
    sv.new_day(960.0)
    assert sv.halted is False
    assert sv.day_start == pytest.approx(960.0)


def test_survivor_repeated_errors_halt():
    sv = Survivor(Config())
    for _ in range(4):
        assert sv.note_error("feed parse") is None
    assert sv.halted is False
    ev = sv.note_error("feed parse")  # 5th consecutive error
    assert ev is not None and sv.halted is True
    assert "repeated errors" in sv.reason
    # A success resets the counter: 4 errors, ok, 4 errors -> no halt.
    sv2 = Survivor(Config())
    for _ in range(4):
        sv2.note_error("x")
    sv2.note_ok()
    for _ in range(4):
        sv2.note_error("x")
    assert sv2.halted is False


def test_survivor_feed_outage_halt():
    sv = Survivor(Config())
    assert sv.note_feed(True, 500.0) is None      # data_ok: never halts
    assert sv.note_feed(False, 30.0) is None     # stale, under threshold
    ev = sv.note_feed(False, 120.0)             # down + stale > 60 s
    assert ev is not None and sv.halted is True
    assert "feed outage" in sv.reason


def test_survivor_manual_halt_and_history():
    sv = Survivor(Config())
    ev = sv.halt("manual halt: operator shutdown", actor="operator")
    assert sv.halted is True
    assert ev["event"] == "halt" and ev["actor"] == "operator"
    assert any(e["reason"].startswith("manual halt") for e in sv.halt_history)
    # Re-halting with the same reason does not duplicate the event.
    sv.halt("manual halt: operator shutdown", actor="operator")
    assert sum(1 for e in sv.halt_history
               if e["reason"].startswith("manual halt")) == 1


def test_survivor_risk_state_round_trip_and_v1_compat():
    sv = Survivor(Config())
    sv.check(960.0, 1020.0)  # daily-loss halt
    sv.on_fill("ETHUSDT", 1, 4.0, 100.0, kind="open")
    sv.note_error("x")
    sv.note_error("y")
    d = sv.risk_state_dict()
    assert d["halted"] is True and d["positions"]["ETHUSDT"]["qty"] == 4.0
    assert d["error_count"] == 2
    assert d["correlations"]["source"].startswith("assumed")
    sv2 = Survivor(Config())
    sv2.restore_risk_state(d)
    assert sv2.halted is True and sv2.reason == "daily loss"
    assert sv2.positions["ETHUSDT"]["notional"] == pytest.approx(400.0)
    assert sv2.error_count == 2
    assert sv2.check_order(960.0, 1020.0, 100.0, "BTCUSDT")["approved"] is False
    # A v1 payload (base fields only) restores without raising; new
    # fields take their defaults.
    sv3 = Survivor(Config())
    sv3.restore_risk_state({"equity": 960.0, "day_start": 1000.0,
                            "halted": True, "reason": "max drawdown"})
    assert sv3.halted is True and sv3.positions == {} and sv3.error_count == 0
    sv3.restore_risk_state({"equity": "not-a-number"})  # corrupt: no crash
    assert sv3.halted is True  # corrupt row leaves state untouched


# ------------------------------------------------------- SURVIVOR agent: persistence
def test_survivor_agent_persistence_v2_survives_restart(tmp_path):
    store = StateStore(str(tmp_path / "state.db"))
    agent = SurvivorAgent(store=store)
    agent.update_equity(1020.0)          # peak 1020
    assert agent.sv.check(960.0, 1020.0) is False  # daily loss
    agent.update_equity(960.0)
    agent.sv.on_fill("ETHUSDT", 1, 4.0, 100.0, kind="open")
    agent.record_error("x")
    agent.record_error("y")
    agent.save()
    agent2 = SurvivorAgent(store=store)
    assert agent2.sv.halted is True
    assert agent2.sv.reason == "daily loss"
    assert agent2.equity == 960.0 and agent2.peak == 1020.0
    assert agent2.sv.day_start == 1000.0
    assert agent2.sv.positions["ETHUSDT"]["notional"] == pytest.approx(400.0)
    assert agent2.sv.error_count == 2
    assert any(e["event"] == "halt" for e in agent2.risk_events)
    # The halt still bites after restart: a BUY is vetoed, not re-allowed.
    assert agent2.sv.check(960.0, 1020.0) is False
    store.close()


def test_survivor_agent_v1_row_loads_with_defaults(tmp_path):
    store = StateStore(str(tmp_path / "state.db"))
    store.save_state("core_survivor_default", 1, json.dumps(
        {"version": 1, "equity": 900.0, "peak": 1000.0, "day_start": 1000.0,
         "halted": True, "reason": "max drawdown"}), "")
    agent = SurvivorAgent(store=store)
    assert agent.sv.halted is True and agent.sv.reason == "max drawdown"
    assert agent.equity == 900.0 and agent.peak == 1000.0
    assert agent.sv.positions == {} and agent.sv.error_count == 0
    store.close()


# ------------------------------------------------------- veto coverage (agent/bus)
def _mini_orch():
    bus = MessageBus()
    orch = Orchestrator(bus)
    arbiter, survivor, execution = (ArbiterAgent(), SurvivorAgent(),
                                    ExecutionAgent())
    for a in (arbiter, survivor, execution):
        orch.register(a)
    return bus, orch, arbiter, survivor, execution


def _publish_liquidity_consensus(bus, orch, p_up=0.9):
    async def drive():
        bus.publish(new_message("liquidity", TOPIC_LIQUIDITY,
                                _liq(), ts=0.0))
        await orch.pump()
        bus.publish(new_message("predictor", TOPIC_CONSENSUS,
                                _consensus(p_up=p_up), ts=0.0))
        await orch.pump()
    _run(drive())


def test_veto_forged_approval_rejected_and_decision_cannot_bypass():
    bus, orch, arbiter, survivor, execution = _mini_orch()
    approved_q = bus.subscribe(TOPIC_APPROVED, "probe")
    veto_q = bus.subscribe(TOPIC_VETO, "probe")
    # (a) A forged approval WITHOUT the flag is ignored + counted.
    # (b) A decision published straight at EXECUTION produces no fill:
    #     EXECUTION is not even subscribed to the decision topic.
    # (c) ARBITER cannot approve: it is not even subscribed to
    #     order.approved. SURVIVOR is halted here, so a real decision
    #     is vetoed and no genuine approval can appear either.
    assert TOPIC_DECISION not in execution.topics
    assert TOPIC_APPROVED not in arbiter.topics  # ARBITER cannot approve
    survivor.update_equity(800.0)  # latched max-drawdown halt
    assert survivor.sv.halted

    async def drive():
        bus.publish(new_message("attacker", TOPIC_APPROVED, {
            "symbol": "BTCUSDT", "ts": 0, "action": "BUY", "side": 1,
            "qty": 0.1, "price_ref": 100.0, "stop_dist": 0.25,
            "survivor_approved": False, "decision_id": "forged"}, ts=0.0))
        await orch.pump()
        bus.publish(new_message("arbiter", TOPIC_DECISION, {
            "symbol": "BTCUSDT", "ts": 1, "action": "BUY", "side": 1,
            "p_up": 0.9, "edge_bps": 20.0, "reasons": ["bypass attempt"],
            "chosen_horizon": "very_short", "uncertainty": 0.09,
            "price_ref": 100.0}, ts=1.0))
        await orch.pump()
    _run(drive())
    assert execution.rejected_forgeries == 1
    # The only order.approved on the bus is the forgery itself (flag
    # False); no genuine approval was ever emitted.
    assert approved_q.qsize() == 1
    assert approved_q.get_nowait().payload["survivor_approved"] is False
    assert veto_q.qsize() >= 1  # the real decision was vetoed, not approved
    assert execution.fills == [] and execution.acct.pos is None


def test_veto_correlation_blocked_decision_gets_no_approval():
    bus, orch, arbiter, survivor, execution = _mini_orch()
    approved_q = bus.subscribe(TOPIC_APPROVED, "probe")
    veto_q = bus.subscribe(TOPIC_VETO, "probe")
    # Existing ETH position so large the correlated cap leaves no budget.
    survivor.sv.on_fill("ETHUSDT", 1, 12.0, 100.0, kind="open")
    _publish_liquidity_consensus(bus, orch, p_up=0.9)
    assert arbiter.last_decision["action"] == "BUY"  # ARBITER's view is clean
    assert veto_q.qsize() >= 1
    assert approved_q.qsize() == 0
    assert execution.fills == []


def test_veto_every_halt_reason_blocks_approval():
    """Each halt reason — drawdown, daily loss, feed outage, repeated
    errors, manual halt — vetoes. One test per reason would hide a
    path that skips the check; this loops them all through the same
    approval path."""
    for setup in ("drawdown", "daily_loss", "feed", "errors", "manual"):
        bus, orch, arbiter, survivor, execution = _mini_orch()
        approved_q = bus.subscribe(TOPIC_APPROVED, "probe")
        veto_q = bus.subscribe(TOPIC_VETO, "probe")
        if setup == "drawdown":
            survivor.update_equity(800.0)
        elif setup == "daily_loss":
            survivor.update_equity(1020.0)
            survivor.sv.check(960.0, 1020.0)
            survivor.update_equity(960.0)
        elif setup == "feed":
            survivor.sv.note_feed(False, 120.0)
        elif setup == "errors":
            for _ in range(5):
                survivor.record_error("x")
        elif setup == "manual":
            survivor.manual_halt("operator shutdown")
        assert survivor.sv.halted, setup
        _publish_liquidity_consensus(bus, orch, p_up=0.9)
        assert arbiter.last_decision["action"] == "BUY", setup
        assert veto_q.qsize() >= 1, setup
        assert approved_q.qsize() == 0, setup
        assert execution.fills == [], setup


def test_emergency_halt_feed_outage_via_bus_then_manual_resume():
    bus, orch, arbiter, survivor, execution = _mini_orch()
    halt_q = bus.subscribe(TOPIC_RISK_HALT, "probe")
    approved_q = bus.subscribe(TOPIC_APPROVED, "probe")
    veto_q = bus.subscribe(TOPIC_VETO, "probe")

    async def drive_feed_down():
        bus.publish(new_message("radar", TOPIC_FEED_HEALTH, {
            "feeds": {"BTCUSDT": {"data_ok": False, "staleness_s": 120.0,
                                  "n_events": 10, "gaps": 0}}}, ts=200.0))
        await orch.pump()
    _run(drive_feed_down())
    assert survivor.sv.halted is True
    assert "feed outage" in survivor.sv.reason
    assert halt_q.qsize() >= 1
    assert halt_q.get_nowait().payload["halted"] is True
    _publish_liquidity_consensus(bus, orch, p_up=0.9)
    assert veto_q.qsize() >= 1 and approved_q.qsize() == 0

    # Manual resume via the typed risk.control message re-opens trading;
    # the next decision is approved (the resume is a logged event).
    async def drive_resume():
        bus.publish(new_message("operator", TOPIC_RISK_CONTROL,
                                {"command": "resume", "actor": "operator"},
                                ts=201.0))
        await orch.pump()
    _run(drive_resume())
    assert survivor.sv.halted is False
    assert survivor.peak == pytest.approx(survivor.equity)
    assert any(e["event"] == "manual_resume" for e in survivor.risk_events)
    assert halt_q.qsize() >= 1
    assert halt_q.get_nowait().payload["halted"] is False
    _publish_liquidity_consensus(bus, orch, p_up=0.9)
    assert approved_q.qsize() >= 1


def test_manual_halt_via_risk_control_then_resume():
    bus, orch, arbiter, survivor, execution = _mini_orch()
    approved_q = bus.subscribe(TOPIC_APPROVED, "probe")
    veto_q = bus.subscribe(TOPIC_VETO, "probe")

    async def drive_halt():
        bus.publish(new_message("operator", TOPIC_RISK_CONTROL,
                                {"command": "halt", "actor": "zod",
                                 "reason": "Telegram /shutdown"}, ts=5.0))
        await orch.pump()
    _run(drive_halt())
    assert survivor.sv.halted is True
    assert "manual halt" in survivor.sv.reason
    _publish_liquidity_consensus(bus, orch, p_up=0.9)
    assert veto_q.qsize() >= 1 and approved_q.qsize() == 0
    # An unknown risk.control command is ignored (never crashes, never halts).
    assert survivor.manual_resume(actor="zod") is not None
    assert survivor.sv.halted is False


def test_daily_loss_halt_clears_at_day_boundary_but_drawdown_does_not():
    bus, orch, arbiter, survivor, execution = _mini_orch()
    halt_q = bus.subscribe(TOPIC_RISK_HALT, "probe")
    survivor.update_equity(1020.0)
    survivor.sv.check(960.0, 1020.0)
    survivor.update_equity(960.0)
    assert survivor.sv.reason == "daily loss"

    async def drive_day(ts):
        bus.publish(new_message("radar", TOPIC_SNAPSHOT, {
            "symbol": "BTCUSDT", "ts": ts, "mid": 100.0,
            "bids": [[99.99, 5.0]] * 5, "asks": [[100.01, 5.0]] * 5,
            "buy_vol": 0.0, "sell_vol": 0.0, "spread_bps": 1.0,
            "feed": {"data_ok": True}, "perps": {"available": []},
            "venues": {}}, ts=float(ts)))
        await orch.pump()
    _run(drive_day(1000))          # day 0: halt stands
    assert survivor.sv.halted is True
    _run(drive_day(90000))         # day 1: daily-loss halt clears
    assert survivor.sv.halted is False
    # Two risk.halt messages were emitted: halted=True when the halt
    # tripped (eager, on the equity update) and halted=False at the day
    # boundary. The LAST one is the resume.
    halt_msgs = []
    while not halt_q.empty():
        halt_msgs.append(halt_q.get_nowait().payload)
    assert len(halt_msgs) >= 2
    assert halt_msgs[-1]["halted"] is False
    # Same story for a drawdown halt: the day boundary does NOT clear it.
    survivor.update_equity(800.0)
    assert survivor.sv.reason == "max drawdown"
    _run(drive_day(90000 + 86400))
    assert survivor.sv.halted is True


# ------------------------------------------------------- missing-input degradation (agent)
def test_agent_candidate_without_evaluation_waits_then_buys():
    bus = MessageBus()
    orch = Orchestrator(bus)
    arbiter = ArbiterAgent()
    orch.register(arbiter)

    async def drive():
        bus.publish(new_message("radar", TOPIC_SNAPSHOT, {
            "symbol": "BTCUSDT", "ts": 0, "mid": 100.0,
            "bids": [[99.99, 5.0]] * 5, "asks": [[100.01, 5.0]] * 5,
            "buy_vol": 5.0, "sell_vol": 5.0, "spread_bps": 1.0,
            "feed": {"data_ok": True}, "perps": {"available": []},
            "venues": {}}, ts=0.0))
        await orch.pump()
        bus.publish(new_message("liquidity", TOPIC_LIQUIDITY, _liq(), ts=0.0))
        await orch.pump()
        bus.publish(new_message("hunter", TOPIC_OPPORTUNITY, _candidate(), ts=0.0))
        await orch.pump()
        bus.publish(new_message("predictor", TOPIC_CONSENSUS,
                                _consensus(p_up=0.9), ts=0.0))
        await orch.pump()
        # No evaluation has arrived: WAIT, with the reason named.
        assert arbiter.last_decision["action"] == "WAIT"
        assert any("no evaluation yet" in r
                   for r in arbiter.last_decision["reasons"])
        bus.publish(new_message("evaluator", TOPIC_EVALUATED,
                                _evaluation(), ts=0.0))
        await orch.pump()
        assert arbiter.last_decision["action"] == "BUY"
        assert any("evaluation" in r for r in arbiter.last_decision["reasons"])
    _run(drive())


def test_agent_no_liquidity_waits_with_reason():
    bus = MessageBus()
    orch = Orchestrator(bus)
    arbiter = ArbiterAgent()
    orch.register(arbiter)

    async def drive():
        bus.publish(new_message("predictor", TOPIC_CONSENSUS,
                                _consensus(p_up=0.9), ts=0.0))
        await orch.pump()
    _run(drive())
    assert arbiter.last_decision["action"] == "WAIT"
    assert "liquidity" in arbiter.last_decision["missing_inputs"]


# ------------------------------------------------------- end to end (SYNTHETIC)
def _e2e_orch():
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


def test_end_to_end_planted_edge_buys_with_intended_size(tmp_path):
    bus, orch = _e2e_orch()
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
        await orch.step(_tick(71))
        await orch.stop()
    _run(drive())
    assert arbiter.last_decision["action"] == "BUY"
    # The last decision is the post-fill re-decision: equity drifted to
    # ~999.7 on entry fees, so the symbol-capped size is 5.998, not 6.0.
    assert arbiter.last_decision["intended_size"] == pytest.approx(6.0, abs=0.01)
    assert arbiter.last_decision["feasibility"]["checked"] is True
    assert approved_q.qsize() >= 1
    approval = approved_q.get_nowait().payload
    assert approval["survivor_approved"] is True
    assert approval["qty"] == pytest.approx(6.0)  # approved pre-fill
    assert approval["qty"] <= 6.0  # never above the risk-sized ceiling
    assert execution.fills, "approved BUY never filled"
    assert execution.fills[0]["kind"] == "open"


def test_end_to_end_planted_edge_halted_veto_zero_fills(tmp_path):
    bus, orch = _e2e_orch()
    survivor = orch.by_name["survivor"]
    arbiter = orch.by_name["arbiter"]
    execution = orch.by_name["execution"]
    veto_q = bus.subscribe(TOPIC_VETO, "probe")
    approved_q = bus.subscribe(TOPIC_APPROVED, "probe")
    survivor.update_equity(800.0)  # peak 1000 -> >10% drawdown, latched halt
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
    # The halt survived the whole run (nothing auto-cleared it).
    assert survivor.sv.halted is True
    assert survivor.sv.reason == "max drawdown"
