from predator.propfirm.rules import RuleSet, PropFirmMonitor


def curve(vals, step=3600.0, t0=86400.0 * 10): return [(t0 + i * step, v) for i, v in enumerate(vals)]


def tr(day, net, hold=300): return {"closed_ts": 86400.0 * (10 + day) + 100, "opened_ts": 86400.0 * (10 + day) + 100 - hold, "net": net}


def test_static_vs_trailing_drawdown():
    st = PropFirmMonitor(RuleSet(overall_drawdown_pct=10, drawdown_type="static", daily_drawdown_pct=None))
    tl = PropFirmMonitor(RuleSet(overall_drawdown_pct=10, drawdown_type="trailing", daily_drawdown_pct=None))
    c = curve([1000, 1100, 1010, 985])
    assert st.evaluate(c, [])["status"] != "FAILED"
    r = tl.evaluate(c, []); assert r["status"] == "FAILED" and "overall" in r["violations"][0]    # 990 floor from 1100 peak


def test_daily_drawdown_resets_each_day():
    m = PropFirmMonitor(RuleSet(daily_drawdown_pct=5, overall_drawdown_pct=None))
    c = [(86400.0 * 10, 1000), (86400.0 * 10 + 100, 940)]; assert "daily" in m.evaluate(c, [])["violations"][0]
    c2 = [(86400.0 * 10, 1000), (86400.0 * 10 + 100, 960), (86400.0 * 11, 960), (86400.0 * 11 + 100, 925)]; assert m.evaluate(c2, [])["status"] != "FAILED"


def test_consistency_min_days_target_and_automation_warning():
    r = RuleSet(profit_target_pct=5, min_trading_days=3, consistency_max_day_share_pct=50, daily_drawdown_pct=None, overall_drawdown_pct=None)
    m = PropFirmMonitor(r); trades = [tr(0, 40), tr(1, 5), tr(2, 5)]
    res = m.evaluate(curve([1000, 1050]), trades); assert res["status"] == "FAILED" and "consistency" in res["violations"][0]
    trades = [tr(0, 20), tr(1, 15), tr(2, 15)]; res = m.evaluate(curve([1000, 1050]), trades); assert res["status"] == "PASSED"
    assert res["warning"] and "UNKNOWN" in res["warning"]


def test_guard_halts_before_breach():
    m = PropFirmMonitor(RuleSet(overall_drawdown_pct=10, drawdown_type="static", daily_drawdown_pct=None))
    assert m.guard(0, 960) is None and m.guard(1, 905) is not None
