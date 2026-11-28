"""Stage 11 — Prop-firm adapter (Part 13) + SafeUpdater bound.

Covers: every rule enforced (daily / overall drawdown, static vs
trailing, profit target, leverage, position limits, minimum trading
days, consistency, news with a canned calendar event and with NoOp
data, weekend on event time); the adapter never weakens SURVIVOR
(SURVIVOR halt => adapter blocks; no SURVIVOR approval => no order);
the SafeUpdater cumulative-offset bound (the Stage 10 failure mode);
config loading (example template, unknown keys rejected, disabled
rules inert, env vars); and backtest validation via
``validate_challenge`` plus the committed ``stage11_report.json``.

No network, no wall clock (all times are explicit event-time ts),
cwd-independent (paths anchored on ``__file__``).
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from core.config import Config
from core.loss_analysis import SafeUpdater
from core.propfirm import (
    PropFirmAdapter, PropFirmRules, example_rules, load_rules,
    validate_challenge,
)
from core.survivor import Survivor
from core.agents.macro import FileMacroProvider, NoOpMacroProvider


def _ts(y, m, d, h=12, minute=0):
    return datetime(y, m, d, h, minute, tzinfo=timezone.utc).timestamp()


def _friday_late():
    # 2026-11-27 is a Friday (asserted, not assumed).
    ts = _ts(2026, 11, 27, 22)
    assert datetime.fromtimestamp(ts, tz=timezone.utc).weekday() == 4
    return ts


def _wednesday_noon():
    ts = _ts(2026, 11, 25, 12)
    assert datetime.fromtimestamp(ts, tz=timezone.utc).weekday() == 2
    return ts


# ------------------------------------------------------------ daily drawdown
def test_daily_drawdown_trailing_follows_peak():
    a = PropFirmAdapter(initial_capital=1000.0)
    a.update_equity(1000.0, 1000.0)
    a.update_equity(1100.0, 2000.0)   # intraday peak 1100
    a.update_equity(1040.0, 3000.0)   # -5.45% from the peak, still +4% on the day
    assert len(a.breaches) == 1
    assert a.breaches[0]["rule"] == "daily_drawdown"
    assert "trailing" in a.breaches[0]["detail"]
    # The breach latches: even after equity recovers, new positions stay blocked.
    a.update_equity(1120.0, 4000.0)
    assert a.check_new_position("BTCUSDT", 100.0, 5000.0)["approved"] is False


def test_daily_drawdown_static_uses_day_start():
    rules = PropFirmRules(daily_dd_trailing=False)
    a = PropFirmAdapter(rules=rules, initial_capital=1000.0)
    a.update_equity(1000.0, 1000.0)
    a.update_equity(1100.0, 2000.0)
    a.update_equity(1040.0, 3000.0)   # +4% vs day-start: no breach under static
    assert a.breaches == []
    assert a.check_new_position("BTCUSDT", 100.0, 4000.0)["approved"] is True
    a.update_equity(940.0, 5000.0)    # -6% vs day-start: breach
    assert a.breaches and a.breaches[0]["rule"] == "daily_drawdown"
    assert "static" in a.breaches[0]["detail"]


def test_overall_drawdown_trailing_vs_static():
    # Daily rule disabled here: it would fire first on the same dip.
    trailing = PropFirmAdapter(
        rules=PropFirmRules(daily_dd_enabled=False), initial_capital=1000.0)
    trailing.update_equity(1100.0, 1000.0)
    trailing.update_equity(950.0, 2000.0)  # -13.6% trailing, -5% static
    assert trailing.breaches[0]["rule"] == "overall_drawdown"
    static = PropFirmAdapter(
        rules=PropFirmRules(daily_dd_enabled=False, overall_dd_trailing=False),
        initial_capital=1000.0)
    static.update_equity(1100.0, 1000.0)
    static.update_equity(950.0, 2000.0)
    assert static.breaches == []
    static.update_equity(890.0, 3000.0)   # -11% vs initial: breach
    assert static.breaches[0]["rule"] == "overall_drawdown"


def test_drawdown_breach_latched_until_manual_reset():
    # Daily rule disabled: the test is about the overall latch.
    a = PropFirmAdapter(rules=PropFirmRules(daily_dd_enabled=False),
                        initial_capital=1000.0)
    a.update_equity(890.0, 1000.0)  # -11% vs initial, over the 10% overall limit
    assert a.breached
    a.update_equity(1000.0, 2000.0)  # fully recovered — still latched
    assert a.check_new_position("BTCUSDT", 100.0, 3000.0)["approved"] is False
    ev = a.manual_reset(actor="operator-test")
    assert ev["cleared_breaches"] == ["overall_drawdown"]
    assert a.breaches == []
    assert a.check_new_position("BTCUSDT", 100.0, 3000.0)["approved"] is True


def test_profit_target_detected():
    a = PropFirmAdapter(initial_capital=1000.0)
    a.update_equity(1079.0, 1000.0)
    assert a.target_reached is False
    a.update_equity(1080.0, 2000.0)  # exactly +8%
    assert a.target_reached is True
    assert a.target_reached_ts == 2000.0
    assert a.challenge_status()["profit_target_reached"] is True


# ------------------------------------------------------------ leverage / positions
def test_leverage_cap_enforced():
    # Position limits loosened so the leverage cap is what binds.
    a = PropFirmAdapter(
        rules=PropFirmRules(max_symbol_notional=3.0, max_total_notional=3.0),
        initial_capital=1000.0)
    a.update_equity(1000.0, _wednesday_noon())
    ok = a.check_new_position("BTCUSDT", 3000.0, _wednesday_noon())
    assert ok["approved"] is True
    bad = a.check_new_position("BTCUSDT", 3001.0, _wednesday_noon())
    assert bad["approved"] is False
    assert "leverage" in bad["veto_reason"]


def test_position_limits_enforced():
    a = PropFirmAdapter(initial_capital=1000.0)
    ts = _wednesday_noon()
    a.update_equity(1000.0, ts)
    # Per-symbol: 600 open + 500 new > 100% of equity.
    a.note_fill("BTCUSDT", 1, 6.0, 100.0, kind="open", ts=ts)
    r = a.check_new_position("BTCUSDT", 500.0, ts)
    assert r["approved"] is False
    assert "per-symbol" in r["veto_reason"]
    # Total: BTC 600 + ETH 600 open, new SOL 400 -> 1600 > 150%.
    a2 = PropFirmAdapter(initial_capital=1000.0)
    a2.update_equity(1000.0, ts)
    a2.note_fill("BTCUSDT", 1, 6.0, 100.0, kind="open", ts=ts)
    a2.note_fill("ETHUSDT", 1, 6.0, 100.0, kind="open", ts=ts)
    r2 = a2.check_new_position("SOLUSDT", 400.0, ts)
    assert r2["approved"] is False
    assert "total notional" in r2["veto_reason"]
    # Max open positions: 3 open, a 4th symbol is refused.
    a3 = PropFirmAdapter(initial_capital=1000.0)
    a3.update_equity(1000.0, ts)
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        a3.note_fill(sym, 1, 1.0, 100.0, kind="open", ts=ts)
    r3 = a3.check_new_position("DOGEUSDT", 100.0, ts)
    assert r3["approved"] is False
    assert "max open positions" in r3["veto_reason"]
    # Closing frees the slot.
    a3.note_fill("SOLUSDT", 1, 1.0, 100.0, kind="close", ts=ts)
    assert a3.check_new_position("DOGEUSDT", 100.0, ts)["approved"] is True


def test_min_trading_days_counted():
    a = PropFirmAdapter(initial_capital=1000.0)
    assert a.challenge_status()["trading_days"] == 0
    for day_ts in (_ts(2026, 11, 23, 10), _ts(2026, 11, 24, 10),
                   _ts(2026, 11, 25, 10)):
        a.note_fill("BTCUSDT", 1, 1.0, 100.0, kind="open", ts=day_ts)
        a.note_fill("BTCUSDT", 1, 1.0, 100.0, kind="close", ts=day_ts)
    st = a.challenge_status()
    assert st["trading_days"] == 3
    assert st["min_days_met"] is False  # min is 5 in the example rules


def test_consistency_triggers_on_dominant_day():
    a = PropFirmAdapter(initial_capital=1000.0)
    a.note_close_pnl(_ts(2026, 11, 23, 12), 100.0)
    a.note_close_pnl(_ts(2026, 11, 24, 12), 10.0)
    c = a.consistency()
    assert c["applicable"] is True
    assert c["max_day_share"] == pytest.approx(100 / 110, abs=1e-4)
    assert c["violated"] is True
    # Balanced days do not trigger.
    b = PropFirmAdapter(initial_capital=1000.0)
    for d in (23, 24, 25, 26):
        b.note_close_pnl(_ts(2026, 11, d, 12), 25.0)
    assert b.consistency()["violated"] is False
    # Non-positive total: not applicable, never the failing rule.
    c2 = PropFirmAdapter(initial_capital=1000.0)
    c2.note_close_pnl(_ts(2026, 11, 23, 12), -50.0)
    assert c2.consistency()["applicable"] is False
    assert c2.consistency()["violated"] is False


# ------------------------------------------------------------ news / weekend
def test_news_blocks_near_canned_event(tmp_path):
    path = tmp_path / "events.jsonl"
    event_ts = _ts(2026, 11, 25, 14, 30)
    path.write_text(json.dumps(
        {"ts": event_ts, "title": "FOMC minutes", "impact": "high",
         "currency": "USD"}) + "\n")
    provider = FileMacroProvider(path)
    assert provider.available is True
    a = PropFirmAdapter(initial_capital=1000.0, macro_provider=provider)
    ts = _wednesday_noon()
    a.update_equity(1000.0, ts)
    # 29 minutes before the event: blocked.
    near = a.check_new_position("BTCUSDT", 100.0, event_ts - 29 * 60)
    assert near["approved"] is False
    assert "news restriction" in near["veto_reason"]
    # 31 minutes before: outside the 30-minute window, allowed.
    far = a.check_new_position("BTCUSDT", 100.0, event_ts - 31 * 60)
    assert far["approved"] is True
    # After the event, inside the window: blocked too.
    after = a.check_new_position("BTCUSDT", 100.0, event_ts + 10 * 60)
    assert after["approved"] is False


def test_news_medium_event_does_not_block(tmp_path):
    path = tmp_path / "events.jsonl"
    event_ts = _ts(2026, 11, 25, 14, 30)
    path.write_text(json.dumps(
        {"ts": event_ts, "title": "Retail sales", "impact": "medium",
         "currency": "USD"}) + "\n")
    a = PropFirmAdapter(initial_capital=1000.0,
                        macro_provider=FileMacroProvider(path))
    a.update_equity(1000.0, _wednesday_noon())
    assert a.check_new_position(
        "BTCUSDT", 100.0, event_ts)["approved"] is True


def test_news_inert_with_noop_provider():
    a = PropFirmAdapter(initial_capital=1000.0,
                        macro_provider=NoOpMacroProvider())
    st = a.news_status(_wednesday_noon())
    assert st["available"] is False
    assert st["blocked"] is False
    assert "no calendar data" in st["reason"]
    assert a.check_new_position(
        "BTCUSDT", 100.0, _wednesday_noon())["approved"] is True
    assert a.challenge_status()["news_evaluation"].startswith("unevaluated")


def test_weekend_blocks_friday_late_on_event_time():
    a = PropFirmAdapter(initial_capital=1000.0)
    a.update_equity(1000.0, _friday_late())
    blocked, _ = a.weekend_blocked(_friday_late())
    assert blocked is True
    assert a.check_new_position(
        "BTCUSDT", 100.0, _friday_late())["approved"] is False
    # Friday 20:00 UTC is still inside the window's open hours.
    assert a.weekend_blocked(_ts(2026, 11, 27, 20))[0] is False
    # Saturday, Sunday, Monday 00:30 blocked; Monday 01:00 open.
    assert a.weekend_blocked(_ts(2026, 11, 28, 12))[0] is True
    assert a.weekend_blocked(_ts(2026, 11, 29, 12))[0] is True
    assert a.weekend_blocked(_ts(2026, 11, 30, 0, 30))[0] is True
    assert a.weekend_blocked(_ts(2026, 11, 30, 1, 0))[0] is False
    # Wednesday noon is never blocked.
    assert a.weekend_blocked(_wednesday_noon())[0] is False
    # Flat-before-weekend only REPORTS (never closes anything).
    a2 = PropFirmAdapter(
        rules=PropFirmRules(flat_before_weekend=True),
        initial_capital=1000.0)
    a2.note_fill("BTCUSDT", 1, 1.0, 100.0, kind="open", ts=_wednesday_noon())
    assert a2.flat_before_weekend() == ["BTCUSDT"]
    assert PropFirmAdapter(initial_capital=1000.0).flat_before_weekend() == []


# ------------------------------------------------------------ SURVIVOR supremacy
def test_adapter_never_weakens_survivor():
    sv = Survivor(Config())
    a = PropFirmAdapter(initial_capital=1000.0)
    ts = _wednesday_noon()
    # SURVIVOR halted => adapter also blocks, and names SURVIVOR.
    sv.halt("max drawdown")
    surv = sv.check_order(1000.0, 1000.0, 100.0, "BTCUSDT")
    assert surv["approved"] is False
    out = a.check_order(surv, "BTCUSDT", 100.0, ts)
    assert out["approved"] is False
    assert out["survivor_approved"] is False
    assert out["veto_reason"] == "max drawdown"  # SURVIVOR's reason, verbatim
    assert "SURVIVOR" in out["reasons"][0]  # the adapter names the veto source
    # Adapter approval WITHOUT a SURVIVOR approval is NOT an order.
    forged = {"approved": False, "veto_reason": "daily loss"}
    out2 = a.check_order(forged, "BTCUSDT", 100.0, ts)
    assert out2["approved"] is False
    assert out2["propfirm_approved"] is False
    # Both approve => the order is approved.
    sv2 = Survivor(Config())
    surv2 = sv2.check_order(1000.0, 1000.0, 100.0, "BTCUSDT")
    assert surv2["approved"] is True
    out3 = a.check_order(surv2, "BTCUSDT", surv2["notional"], ts)
    assert out3["approved"] is True
    assert out3["survivor_approved"] is True
    assert out3["propfirm_approved"] is True
    # Adapter veto on top of a SURVIVOR approval still blocks.
    out4 = a.check_order(surv2, "BTCUSDT", 999999.0, ts)
    assert out4["approved"] is False
    assert out4["survivor_approved"] is True
    assert out4["propfirm_approved"] is False


# ------------------------------------------------------------ SafeUpdater bound (Stage 10 follow-up)
def test_safe_updater_cumulative_offset_bounded():
    up = SafeUpdater()
    max_abs = 0.0
    for i in range(5000):
        rec = up.apply_outcome("very_short", 0.9, 0, resolved=True, ts=float(i))
        max_abs = max(max_abs, abs(rec["offset"]))
        assert abs(rec["offset"]) <= 0.5 + 1e-12
    # The Stage 10 failure mode walked to -4.7491; the bound stops at -0.5.
    assert up.offsets["very_short"] == pytest.approx(-0.5)
    assert max_abs == pytest.approx(0.5)
    capped = [e for e in up.events if e.get("capped")]
    assert len(capped) > 4000  # most steps hit the cap once it is reached
    assert all(e["offset"] == pytest.approx(-0.5) for e in capped)
    # The same sequence in the other direction stops at +0.5.
    up2 = SafeUpdater()
    for i in range(5000):
        up2.apply_outcome("short", 0.1, 1, resolved=True, ts=float(i))
    assert up2.offsets["short"] == pytest.approx(0.5)


def test_safe_updater_decay_is_an_additional_bound():
    # decay 0.1: the offset converges to the fixed point -0.1, well
    # inside the cap, and old evidence fades (offset rises back
    # toward 0 once the losing streak stops).
    up = SafeUpdater(decay=0.1)
    for i in range(5000):
        up.apply_outcome("very_short", 0.9, 0, resolved=True, ts=float(i))
    assert up.offsets["very_short"] == pytest.approx(-0.1, abs=0.005)
    for i in range(5000, 6000):
        up.apply_outcome("very_short", 0.9, 1, resolved=True, ts=float(i))
    assert abs(up.offsets["very_short"]) < 0.05
    # decay=0 (default) keeps the old behaviour except for the cap.
    assert SafeUpdater().decay == 0.0
    with pytest.raises(ValueError):
        SafeUpdater(decay=1.0)
    with pytest.raises(ValueError):
        SafeUpdater(max_cumulative_offset=0.0)


def test_safe_updater_persistence_clamps_legacy_offsets():
    up = SafeUpdater()
    up.offsets["very_short"] = -4.7491  # the Stage 10 shadow value
    restored = SafeUpdater.from_state(up.state_dict())
    assert restored.offsets["very_short"] == pytest.approx(-0.5)
    # A fresh round-trip preserves the bounded offset exactly.
    up2 = SafeUpdater()
    for _ in range(100):
        up2.apply_outcome("very_short", 0.9, 0, resolved=True)
    assert SafeUpdater.from_state(up2.state_dict()).offsets == up2.offsets
    assert SafeUpdater.from_state(up2.state_dict()).max_cumulative_offset == 0.5


# ------------------------------------------------------------ config loading
def test_example_template_loads_and_round_trips():
    path = Path(__file__).resolve().parent.parent / "config" / "propfirm_example.yaml"
    rules = load_rules(path)
    assert rules == example_rules()
    assert rules.daily_dd_limit == pytest.approx(0.05)
    assert rules.profit_target == pytest.approx(0.08)
    assert rules.news_impacts == ("high",)
    assert rules.to_dict() == example_rules().to_dict()
    # The template is labelled EXAMPLE, not any firm's rules.
    text = path.read_text(encoding="utf-8")
    assert "EXAMPLE VALUES ONLY" in text
    assert "NOT ANY REAL FIRM'S RULES" in text


def test_unknown_rule_key_rejected():
    with pytest.raises(ValueError, match="unknown prop-firm rule"):
        PropFirmRules.from_dict({"bogus_rule": {"enabled": True}})
    with pytest.raises(ValueError, match="unknown key"):
        PropFirmRules.from_dict(
            {"daily_drawdown": {"enabled": True, "limt": 0.05}})
    with pytest.raises(ValueError, match="unknown key"):
        PropFirmRules.from_dict({"news": {"enabled": True, "windw_s": 60}})


def test_disabled_rules_inert():
    rules = PropFirmRules(enabled=False)
    a = PropFirmAdapter(rules=rules, initial_capital=1000.0)
    a.update_equity(100.0, _wednesday_noon())  # -90%: would breach everything
    assert a.breaches == []
    assert a.check_new_position(
        "BTCUSDT", 999999.0, _friday_late())["approved"] is True
    # Disabling one rule leaves the others live.
    rules2 = PropFirmRules(daily_dd_enabled=False)
    a2 = PropFirmAdapter(rules=rules2, initial_capital=1000.0)
    a2.update_equity(900.0, 1000.0)  # -10%: daily would trip, overall would not
    assert a2.breaches == []
    a2.update_equity(850.0, 2000.0)  # -15% trailing overall: still enforced
    assert a2.breaches[0]["rule"] == "overall_drawdown"


def test_config_from_env_and_json():
    rules = PropFirmRules.from_env(env={"PROPFIRM_DAILY_DD": "0.02",
                                        "PROPFIRM_MIN_TRADING_DAYS": "10",
                                        "PROPFIRM_ENABLED": "false"})
    assert rules.daily_dd_limit == pytest.approx(0.02)
    assert rules.min_trading_days == 10
    assert rules.enabled is False
    # Unset vars keep defaults; unknown vars are ignored.
    rules2 = PropFirmRules.from_env(env={"PROPFIRM_SOMETHING_ELSE": "x"})
    assert rules2 == example_rules()
    # JSON loading round-trips the example rules.
    rules3 = PropFirmRules.from_dict(json.loads(json.dumps(
        example_rules().to_dict())))
    assert rules3 == example_rules()


def test_adapter_state_round_trip():
    a = PropFirmAdapter(initial_capital=1000.0)
    a.update_equity(1100.0, 1000.0)
    a.update_equity(1040.0, 2000.0)  # daily DD breach latched
    a.note_fill("BTCUSDT", 1, 1.0, 100.0, kind="open", ts=1000.0)
    a.note_close_pnl(1000.0, 40.0)
    b = PropFirmAdapter.from_state(a.state_dict())
    assert b.breaches == a.breaches
    assert b.positions == a.positions
    assert b.day_pnl == a.day_pnl
    assert b.peak == pytest.approx(1100.0)
    assert b.check_new_position("BTCUSDT", 100.0, 3000.0)["approved"] is False


# ------------------------------------------------------------ backtest validation
def _trades_and_curve():
    # Three trades over three event-time days; equity curve points at
    # every open/close ts.
    trades = [
        {"open_ts": 1000.0, "close_ts": 2000.0, "pnl": 50.0,
         "qty": 1.0, "entry": 100.0, "symbol": "BTCUSDT", "side": 1},
        {"open_ts": 87400.0, "close_ts": 88400.0, "pnl": 60.0,
         "qty": 1.0, "entry": 100.0, "symbol": "BTCUSDT", "side": 1},
        {"open_ts": 173800.0, "close_ts": 174800.0, "pnl": -10.0,
         "qty": 1.0, "entry": 100.0, "symbol": "BTCUSDT", "side": 1},
    ]
    curve = [(0.0, 1000.0), (1000.0, 1000.0), (2000.0, 1050.0),
             (87400.0, 1050.0), (88400.0, 1110.0),
             (173800.0, 1110.0), (174800.0, 1100.0)]
    return trades, curve


def test_validate_challenge_identifies_binding_rule():
    trades, curve = _trades_and_curve()
    # Target 8% is reached (+11%), 3 trading days meet the minimum of
    # 2 — but day 1 contributed 60% of the +100 total profit, so the
    # consistency rule (30%) is the binding failure.
    # Weekend disabled: the synthetic ts fall on a Saturday in 1970 and
    # this test is about consistency, not the weekend rule.
    rules = PropFirmRules(min_trading_days=2, profit_target=0.08,
                          weekend_enabled=False)
    rep = validate_challenge(trades, curve, rules=rules, initial_capital=1000.0)
    assert rep["challenge"]["verdict"] == "failed"
    assert "consistency" in rep["binding_rule"]
    assert rep["n_trades_blocked"] == 0
    assert rep["foregone_pnl"] == pytest.approx(0.0)
    assert rep["net_pnl_admitted"] == pytest.approx(100.0)


def test_validate_challenge_drawdown_blocks_losing_tail():
    trades, _ = _trades_and_curve()
    # Intraday dip on day 0: peak 1100 at trade 1's close, then 1040
    # before trade 2 opens — a 5.45% trailing daily drawdown, over
    # the 5% limit. The breach latches at ts=2500, so trades 2 and 3
    # are blocked and their PnL (+60, -10) is foregone.
    curve_dd = [(0.0, 1000.0), (1000.0, 1000.0), (2000.0, 1100.0),
                (2500.0, 1040.0), (3000.0, 1040.0), (4000.0, 1100.0),
                (5000.0, 1100.0), (6000.0, 1090.0)]
    trades_dd = [
        {"open_ts": 1000.0, "close_ts": 2000.0, "pnl": 100.0,
         "qty": 1.0, "entry": 100.0, "symbol": "BTCUSDT", "side": 1},
        {"open_ts": 3000.0, "close_ts": 4000.0, "pnl": 60.0,
         "qty": 1.0, "entry": 100.0, "symbol": "BTCUSDT", "side": 1},
        {"open_ts": 5000.0, "close_ts": 6000.0, "pnl": -10.0,
         "qty": 1.0, "entry": 100.0, "symbol": "BTCUSDT", "side": 1},
    ]
    rep = validate_challenge(trades_dd, curve_dd,
                             rules=PropFirmRules(min_trading_days=1,
                                                 weekend_enabled=False),
                             initial_capital=1000.0)
    assert rep["n_trades_blocked"] == 2
    assert "daily_drawdown" in rep["binding_rule"]
    assert rep["foregone_pnl"] == pytest.approx(50.0)  # +60 and -10
    assert rep["net_pnl_admitted"] == pytest.approx(100.0)
    assert rep["challenge"]["breaches"][0]["rule"] == "daily_drawdown"


def test_committed_stage11_report():
    path = Path(__file__).resolve().parent.parent / "stage11_report.json"
    rep = json.loads(path.read_text(encoding="utf-8"))
    assert rep["provenance"] == "synthetic"
    v = rep["validation"]
    assert v["challenge"]["verdict"] in ("passed", "failed", "pending")
    assert v["binding_rule"]  # a binding rule is identified, not empty
    assert v["n_trades_unfiltered"] == 272  # same walk-forward as Stage 10
    assert v["foregone_pnl"] == pytest.approx(
        v["net_pnl_unfiltered"] - v["net_pnl_admitted"], abs=0.01)
    b = rep["safe_updater_bound"]
    assert b["within_cap"] is True
    assert abs(b["final_offset"]) <= b["cap"] + 1e-12
    assert rep["baseline_disabled_rules"]["n_trades_blocked"] == 0
