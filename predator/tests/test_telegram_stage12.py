"""Stage 12 tests: Telegram control panel (Part 14) + prop-firm wiring.

- Every command returns real data from a canned runtime state built
  from an actual PaperRuntime run (lifecycle report + live agent
  snapshots) — no placeholder text anywhere.
- Auth: authorized user gets data, stranger gets silence + nothing
  leaks, the attempt is audit-logged.
- Rate limiting: per-command and per-user limits enforced with a
  controllable clock.
- Confirmations: bare /closeall /shutdown /restart NEVER execute;
  confirmed ones do (via the SURVIVOR-checked path on the real
  runtime); codes are single-use, user-bound, expiring.
- Audit log: entries persisted with complete fields.
- Notifications: entry/exit/halt/opportunity/anomaly/daily events
  produce exactly the expected messages, no duplicates, rate limits
  hold; a dead transport queues, the engine keeps trading, and the
  queue drains on reconnect (outage resilience, 12d).
- Prop-firm wiring (12e): adapter after SURVIVOR blocks an order
  SURVIVOR approved when a prop rule trips, and never unblocks a
  SURVIVOR veto; adapter state survives a relay.

No live network anywhere (MockTransport only), fake tokens only
(none at all — the panel never sees a token). Cwd-independent
(tmp_path + Path(__file__) only) and proxy-proof (conftest
sanitizer). All market results are SYNTHETIC (hand-built ticks,
planted edges) and labeled as such.
"""
import asyncio
import json
import re
from pathlib import Path

import pytest

from core.agents.messages import (
    TOPIC_CONSENSUS, TOPIC_EVALUATED, TOPIC_FILL, TOPIC_LOSS_REPORT,
    TOPIC_MEMORY, TOPIC_MONITOR, TOPIC_OPPORTUNITY, TOPIC_RISK_HALT,
    TOPIC_VETO, new_message)
from core.agents.telegram_panel import (
    COMMANDS, MockTransport, PanelEventBridge, PanelNotifier,
    RateLimiter, RuntimeStateProvider, TelegramPanel,
    authorized_ids_from_env, build_panel_from_env, run_panel)
from core.loss_analysis import build_daily_report
from core.paper_runtime import PaperRuntime, _RuntimeStop
from core.propfirm import example_rules
from core.types import Tick

AUTH_UID = 424242
STRANGER_UID = 999999
OTHER_UID = 777777


def _run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------- tick builders (Stage 8 pattern)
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


def _flat_ticks(n, mid=100.0):
    return [_tick(ts, mid=mid) for ts in range(n)]


def _lifecycle_ticks():
    ticks = _flat_ticks(70)
    ticks.append(_tick(70, bid_q=9.0, ask_q=1.0, buy=50.0, sell=5.0))
    ticks.append(_tick(71, ask_q=1.0))
    ticks.append(_tick(72, mid=100.1))
    ticks.append(_tick(73, mid=100.2))
    ticks.append(_tick(74, mid=100.3))
    ticks.append(_tick(75, mid=100.5))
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


def _inject_buy(rt, ts=70):
    """Publish the injected-consensus triple before the tick's pump
    (Stage 8 pattern: monitor/memory state set directly on ARBITER —
    the bus copy still arrives and is idempotent)."""
    arbiter = rt.orch.by_name["arbiter"]
    mon, mem, con = (_trusted_monitor(ts), _friendly_memory(ts),
                     _consensus(ts))
    rt.bus.publish(new_message("test", TOPIC_MONITOR, mon, ts=float(ts)))
    rt.bus.publish(new_message("test", TOPIC_MEMORY, mem, ts=float(ts)))
    rt.bus.publish(new_message("test", TOPIC_CONSENSUS, con, ts=float(ts)))
    arbiter._monitor = mon
    arbiter._memory = mem


async def _drive(rt, ticks, inject_ts=None, after_tick=None):
    """Drive a runtime tick by tick (manual stepping, so the test can
    intervene mid-run). ``after_tick(ts)`` is awaited after each tick.
    Returns the final report."""
    await rt.orch.start()
    try:
        for tick in ticks:
            if inject_ts is not None and tick.ts == inject_ts:
                _inject_buy(rt, inject_ts)
            try:
                await rt._step_tick(rt.symbol, tick)
            except _RuntimeStop:
                # Telegram /shutdown or /restart: the run loop stops
                # after the current tick (state persisted by stop()).
                break
            if after_tick is not None:
                await after_tick(tick.ts)
        return rt.report()
    finally:
        await rt.stop()


def _lifecycle_report(tmp_path):
    """A REAL PaperRuntime lifecycle report (1 trade, target close)
    — the canned runtime state every rendering test below is built
    from. SYNTHETIC (hand-built ticks, planted edge)."""
    ticks = _lifecycle_ticks()
    rt = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)
    rep = _run(_drive(rt, ticks, inject_ts=70))
    assert rep["n_trades"] == 1
    assert rep["ledger"][0]["reason"] == "target"
    return rep


# ------------------------------------------------------- fake clock + fake provider
class FakeClock:
    def __init__(self, now=1_000_000.0):
        self.now = float(now)

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += float(seconds)


class FakeState:
    """Duck-typed provider over a canned runtime state. Control
    methods record calls instead of touching an engine."""

    _MISSING = object()

    def __init__(self, report, *, skill_table=None, consensus=_MISSING,
                 decision=_MISSING, detector_status=None, evaluator=None,
                 loss_report=None, propfirm=None, market=None,
                 current_day=0):
        self._report = report
        self._skill_table = skill_table or {
            "very_short": {"n": 500, "base_rate": 0.5, "skill_raw": 0.22,
                           "skill_cal": 0.27,
                           "monitor": {"status": "live", "trusted": True,
                                       "skill": 0.27, "n": 500,
                                       "n_eff": 33.3, "t_stat": 2.5,
                                       "p_value": 0.01, "demotions": 0,
                                       "brier_cal": 0.2, "brier_base": 0.27}}}
        self._consensus = _consensus() if consensus is self._MISSING \
            else consensus
        self._decision = ({"action": "BUY",
                           "reasons": ["edge 12.0 bps net of costs"],
                           "symbol": "BTCUSDT", "ts": 70}
                          if decision is self._MISSING else decision)
        self._detector_status = detector_status or {
            "detectors": {
                "liquidity_imbalance": {"available": True,
                                        "reason": "live"},
                "liquidation_cascade": {"available": False,
                                        "reason": "no liquidation event seen"},
            }}
        self._evaluator = evaluator or {"n_resolved": 3,
                                        "insufficient_history": True,
                                        "note": "only 3 resolved outcome(s); "
                                                "need >=20"}
        self._loss_report = loss_report
        self._propfirm = propfirm
        self._market = market if market is not None else {
            "available": True, "ts": 75, "mid": 100.5, "bid": 100.495,
            "ask": 100.505, "spread_bps": 1.0, "symbol": "BTCUSDT",
            "last_funding_rate": None,
            "funding_status": "no funding rate seen — charged 0, never invented",
            "feed_health": {"BTCUSDT": {"data_ok": True, "staleness_s": 0.0,
                                        "n_events": 80, "gaps": 0}}}
        self._current_day = current_day
        self.calls = []

    # ---- reads
    def report(self):
        return dict(self._report)

    def market_snapshot(self):
        return dict(self._market)

    def skill_table(self):
        return self._skill_table

    def consensus(self):
        return self._consensus

    def last_decision(self):
        return self._decision

    def detector_status(self, symbol=None):
        return self._detector_status

    def evaluator_summary(self):
        return self._evaluator

    def loss_summary(self):
        return {"n_trades": len(self._report.get("ledger") or []),
                "n_losses": 0, "consecutive_losses": 0,
                "size_multiplier": 1.0, "counts_by_class": {},
                "heads_exceeding_expectation": [],
                "detectors_exceeding_expectation": [],
                "overconfidence_trend": [], "calibration_offsets": {},
                "damped_updates": [], "current_day_report": None}

    def loss_report(self, day):
        if self._loss_report is not None:
            return self._loss_report
        return build_daily_report(day, [], monitor=None, actions=[])

    def current_event_day(self):
        return self._current_day

    def feed_health(self):
        return {"BTCUSDT": {"data_ok": True, "staleness_s": 0.0,
                            "n_events": 80, "gaps": 0}}

    def propfirm_status(self):
        return self._propfirm

    def backtest_reports(self):
        return {}

    def macro_status(self):
        return {"available": False, "provider": "noop", "n_events": 0,
                "events": []}

    def memory_stats(self):
        return {"rows": 42, "reason": None}

    # ---- control (recorded, never executed on an engine)
    def halt(self, actor, reason=""):
        self.calls.append(("halt", actor, reason))
        return {"requested": True, "already_halted": False,
                "takes_effect": "next engine tick"}

    def resume(self, actor):
        self.calls.append(("resume", actor))
        return {"requested": True, "was_halted": True,
                "takes_effect": "next engine tick"}

    def request_close_all(self, actor):
        self.calls.append(("closeall", actor))
        return {"halt_requested": True, "has_position": True,
                "position": {"side": 1, "qty": 5.0, "entry": 100.025,
                             "open_ts": 71},
                "has_working_order": False, "close_requested": True,
                "takes_effect": "next market tick"}

    def request_shutdown(self, actor):
        self.calls.append(("shutdown", actor))
        return {"requested": True, "takes_effect": "after the current tick"}

    def request_restart(self, actor):
        self.calls.append(("restart", actor))
        return {"requested": True, "takes_effect": "after the current tick"}

    @property
    def shutdown_requested(self):
        return any(c[0] == "shutdown" for c in self.calls)

    @property
    def restart_requested(self):
        return any(c[0] == "restart" for c in self.calls)


@pytest.fixture(scope="module")
def lifecycle_rep(tmp_path_factory):
    return _lifecycle_report(tmp_path_factory.mktemp("lifecycle"))


def _panel(state, tmp_path, clock=None, **kw):
    return TelegramPanel(state, authorized_user_ids={AUTH_UID},
                         audit_path=tmp_path / "telegram_audit.jsonl",
                         clock=clock, **kw)


# ------------------------------------------------------- 12a. all commands, real data
def test_all_25_commands_return_real_data(lifecycle_rep, tmp_path):
    """Every Part 14 command returns live-state text: the equity, the
    trade, the head table — never a placeholder."""
    state = FakeState(lifecycle_rep)
    panel = _panel(state, tmp_path)
    for name in COMMANDS:
        if name == "confirm":
            continue  # covered by the confirmation tests
        reply = panel.answer(name, [], AUTH_UID)
        assert isinstance(reply, str) and reply.strip(), name
        lowered = reply.lower()
        assert "placeholder" not in lowered, name
        assert "todo" not in lowered, name
        assert "coming soon" not in lowered, name
        assert "lorem" not in lowered, name
    # Spot-checks that the data is the canned runtime's data, not text.
    dash = panel.answer("dashboard", [], AUTH_UID)
    assert "equity:" in dash and "$1,00" in dash  # live equity ~$1,001.95
    assert "very_short" in dash and "live" in dash
    assert "today: 1 trades" in dash
    hist = panel.answer("history", [], AUTH_UID)
    assert "100.0249" in hist  # the real entry price of the canned trade
    assert "target" in hist
    perf = panel.answer("performance", [], AUTH_UID)
    assert "1 closed trades" in perf and "win rate: 100.0%" in perf
    profit = panel.answer("profit", [], AUTH_UID)
    assert "realized PnL" in profit
    market = panel.answer("market", [], AUTH_UID)
    assert "100.5" in market and "spread" in market
    signals = panel.answer("signals", [], AUTH_UID)
    assert "p_up=0.9" in signals and "BUY" in signals
    conf = panel.answer("confidence", [], AUTH_UID)
    assert "trusted=True" in conf and "skill=0.27" in conf
    risk = panel.answer("risk", [], AUTH_UID)
    assert "halted: False" in risk and "size multiplier: 1.0" in risk


def test_dashboard_without_propfirm_says_so(lifecycle_rep, tmp_path):
    panel = _panel(FakeState(lifecycle_rep, propfirm=None), tmp_path)
    assert "prop-firm: not configured" in panel.answer("dashboard", [], AUTH_UID)


def test_dashboard_with_propfirm_status(lifecycle_rep, tmp_path):
    adapter = __import__("core.propfirm", fromlist=["PropFirmAdapter"])
    pf = adapter.PropFirmAdapter(rules=example_rules())
    state = FakeState(lifecycle_rep, propfirm=pf.challenge_status())
    dash = _panel(state, tmp_path).answer("dashboard", [], AUTH_UID)
    assert "prop-firm: verdict=pending" in dash


def test_missing_sources_say_so_explicitly(tmp_path):
    """No trades, no consensus, no tick: the panel says so — it never
    invents numbers."""
    empty = {"mode": "synthetic", "data_provenance": "synthetic",
             "run_id": "x", "symbol": "BTCUSDT", "ticks": 0, "events": 0,
             "equity": 1000.0, "cash": 1000.0, "peak": 1000.0,
             "drawdown": 0.0, "daily_loss_used": 0.0, "day_start": 1000.0,
             "unrealized_pnl": 0.0, "fees_paid": 0.0, "funding_paid": 0.0,
             "funding_events": 0, "last_funding_rate": None,
             "funding_status": "no funding rate seen — charged 0, never invented",
             "position": None, "working_order": None, "n_fills": 0,
             "fills": [], "n_trades": 0, "ledger": [], "halted": False,
             "halt_reason": "", "error_count": 0, "errors_recorded": 0,
             "agent_errors": {}, "bus_dropped": 0, "skill_table": {},
             "feed_health": {}, "memory_rows": 0,
             "evaluator_outcomes": {"n_resolved": 0,
                                    "insufficient_history": True},
             "loss_analysis": {}}
    state = FakeState(empty, skill_table={}, consensus=None, decision=None,
                      market={"available": False,
                              "reason": "no market tick seen yet"},
                      current_day=None)
    panel = _panel(state, tmp_path)
    assert "No closed trades yet" in panel.answer("performance", [], AUTH_UID)
    assert "No closed trades yet" in panel.answer("history", [], AUTH_UID)
    assert "No open position" in panel.answer("positions", [], AUTH_UID)
    assert "No consensus yet" in panel.answer("signals", [], AUTH_UID)
    assert "no market tick seen yet" in panel.answer("market", [], AUTH_UID)
    assert "No event-day known yet" in panel.answer("daily", [], AUTH_UID)
    assert "No event-day known yet" in panel.answer("report", [], AUTH_UID)


def test_report_daily_weekly_rollups(lifecycle_rep, tmp_path):
    """ /report renders the Stage 9 daily loss report; /daily and
    /weekly roll the ledger up (the canned trade closed on day 0)."""
    loss_rep = build_daily_report(0, [], monitor=None, actions=[])
    state = FakeState(lifecycle_rep, loss_report=loss_rep)
    panel = _panel(state, tmp_path)
    rep = panel.answer("report", [], AUTH_UID)
    assert rep.startswith("LOSS REPORT — day 0")
    assert "losses: 0" in rep
    daily = panel.answer("daily", [], AUTH_UID)
    assert "DAILY — event day 0" in daily
    assert "trades: 1" in daily and "win rate: 100.0%" in daily
    weekly = panel.answer("weekly", [], AUTH_UID)
    assert "WEEKLY" in weekly and "trades: 1" in weekly
    assert "day 0: $" in weekly


def test_start_help_list_all_commands(lifecycle_rep, tmp_path):
    panel = _panel(FakeState(lifecycle_rep), tmp_path)
    for cmd in ("start", "help"):
        text = panel.answer(cmd, [], AUTH_UID)
        assert "PAPER" in text
        for name in ("/dashboard", "/pause", "/resume", "/closeall",
                     "/shutdown", "/restart", "/report", "/daily", "/weekly"):
            assert name in text, (cmd, name)


# ------------------------------------------------------- 12c. security: auth
def test_stranger_gets_silence_and_nothing_leaks(lifecycle_rep, tmp_path):
    panel = _panel(FakeState(lifecycle_rep), tmp_path)
    for cmd in ("dashboard", "balance", "positions", "status", "help"):
        assert panel.handle_update(STRANGER_UID, f"/{cmd}") is None
    # Even a dangerous command from a stranger: silence, no code.
    assert panel.handle_update(STRANGER_UID, "/closeall") is None
    assert panel.handle_update(STRANGER_UID, "/confirm ABCD") is None
    # No audit entry contains any system data.
    entries = panel.audit.read_entries()
    assert entries and all(e["authorized"] is False for e in entries)
    assert all(e["user_id"] == STRANGER_UID for e in entries)
    blob = json.dumps(entries)
    assert "100.025" not in blob and "424242" not in blob


def test_authorized_user_gets_data(lifecycle_rep, tmp_path):
    panel = _panel(FakeState(lifecycle_rep), tmp_path)
    reply = panel.handle_update(AUTH_UID, "/balance")
    assert reply is not None and "Equity:" in reply
    assert "$1,00" in reply  # live equity ~$1,001.95


def test_authorized_ids_from_env(monkeypatch):
    assert authorized_ids_from_env({}) == set()
    assert authorized_ids_from_env(
        {"TELEGRAM_AUTHORIZED_USER_ID": "123, 456"}) == {123, 456}
    assert authorized_ids_from_env(
        {"TELEGRAM_AUTHORIZED_USER_ID": "abc, 789"}) == {789}
    assert authorized_ids_from_env(
        {"TELEGRAM_AUTHORIZED_USER_ID": ""}) == set()


def test_build_panel_from_env_missing_credentials_returns_none(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_AUTHORIZED_USER_ID", raising=False)
    assert build_panel_from_env(object()) is None
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake-token-for-test-only")
    assert build_panel_from_env(object()) is None  # no user id yet
    monkeypatch.setenv("TELEGRAM_AUTHORIZED_USER_ID", "424242")
    panel = build_panel_from_env(object(), state_dir="/tmp")
    assert panel is not None
    assert panel.authorized == {424242}


def test_no_token_in_audit_log_or_replies(lifecycle_rep, tmp_path):
    panel = _panel(FakeState(lifecycle_rep), tmp_path)
    panel.handle_update(AUTH_UID, "/dashboard")
    blob = json.dumps(panel.audit.read_entries())
    assert "TELEGRAM_BOT_TOKEN" not in blob
    assert "fake" not in blob.lower()


# ------------------------------------------------------- 12c. security: rate limiting
def test_per_command_rate_limit_enforced(lifecycle_rep, tmp_path):
    clock = FakeClock()
    panel = _panel(FakeState(lifecycle_rep), tmp_path, clock=clock)
    for _ in range(10):
        reply = panel.handle_update(AUTH_UID, "/status")
        assert "Rate limited" not in reply
    reply = panel.handle_update(AUTH_UID, "/status")
    assert "Rate limited" in reply
    # A different command still works (per-command buckets).
    assert "Rate limited" not in panel.handle_update(AUTH_UID, "/balance")
    # After the window passes, the bucket refills.
    clock.advance(61)
    assert "Rate limited" not in panel.handle_update(AUTH_UID, "/status")


def test_per_user_rate_limit_enforced(lifecycle_rep, tmp_path):
    clock = FakeClock()
    panel = _panel(FakeState(lifecycle_rep), tmp_path, clock=clock)
    cmds = ["/status", "/balance", "/positions", "/risk", "/market",
            "/signals"]
    for i in range(30):
        reply = panel.handle_update(AUTH_UID, cmds[i % len(cmds)])
        assert "Rate limited" not in reply, i
    reply = panel.handle_update(AUTH_UID, "/status")
    assert "Rate limited" in reply


def test_rate_limiter_unit():
    clock = FakeClock()
    lim = RateLimiter(clock=clock)
    for _ in range(3):
        assert lim.allow("k", 3)
    assert not lim.allow("k", 3)
    clock.advance(61)
    assert lim.allow("k", 3)


# ------------------------------------------------------- 12c. security: confirmations
def _extract_code(reply):
    m = re.search(r"/confirm ([0-9A-F]{4})", reply)
    assert m, reply
    return m.group(1)


def test_bare_dangerous_commands_never_execute(lifecycle_rep, tmp_path):
    state = FakeState(lifecycle_rep)
    panel = _panel(state, tmp_path)
    for cmd in ("closeall", "shutdown", "restart"):
        reply = panel.handle_update(AUTH_UID, f"/{cmd}")
        assert reply.startswith(f"Confirm {cmd.upper()}"), reply
        assert state.calls == [], cmd  # nothing executed
        assert cmd not in [c[0] for c in state.calls]


def test_confirmed_dangerous_commands_execute(lifecycle_rep, tmp_path):
    state = FakeState(lifecycle_rep)
    panel = _panel(state, tmp_path)
    for cmd in ("closeall", "shutdown", "restart"):
        code = _extract_code(panel.handle_update(AUTH_UID, f"/{cmd}"))
        reply = panel.handle_update(AUTH_UID, f"/confirm {code}")
        assert "confirmed" in reply.lower(), reply
        assert state.calls[-1][0] == cmd, state.calls
    assert [c[0] for c in state.calls] == ["closeall", "shutdown", "restart"]


def test_confirmation_code_single_use_user_bound_and_expiring(
        lifecycle_rep, tmp_path):
    clock = FakeClock()
    state = FakeState(lifecycle_rep)
    panel = _panel(state, tmp_path, clock=clock)
    # Wrong code: nothing executes.
    assert "Invalid or expired" in panel.handle_update(
        AUTH_UID, "/confirm DEAD")
    assert state.calls == []
    # Right code, wrong user: nothing executes (code is consumed).
    code = _extract_code(panel.handle_update(AUTH_UID, "/closeall"))
    other = TelegramPanel(state, authorized_user_ids={AUTH_UID, OTHER_UID},
                          audit_path=tmp_path / "audit2.jsonl",
                          clock=clock)
    other.conf = panel.conf  # share the pending code
    assert "Invalid or expired" in other.handle_update(
        OTHER_UID, f"/confirm {code}")
    assert state.calls == []
    # Fresh code, right user, after expiry: nothing executes.
    code_exp = _extract_code(panel.handle_update(AUTH_UID, "/closeall"))
    clock.advance(301)
    assert "Invalid or expired" in panel.handle_update(
        AUTH_UID, f"/confirm {code_exp}")
    assert state.calls == []
    # Fresh code executes once, then is dead.
    code2 = _extract_code(panel.handle_update(AUTH_UID, "/shutdown"))
    assert "confirmed" in panel.handle_update(
        AUTH_UID, f"/confirm {code2}").lower()
    assert "Invalid or expired" in panel.handle_update(
        AUTH_UID, f"/confirm {code2}")
    assert [c[0] for c in state.calls] == ["shutdown"]


def test_pause_resume_via_provider(lifecycle_rep, tmp_path):
    state = FakeState(lifecycle_rep)
    panel = _panel(state, tmp_path)
    assert "PAUSED" in panel.handle_update(AUTH_UID, "/pause")
    resume_reply = panel.handle_update(AUTH_UID, "/resume")
    assert "Resume requested" in resume_reply
    assert [c[0] for c in state.calls] == ["halt", "resume"]


# ------------------------------------------------------- 12c. security: audit log
def test_audit_log_persists_complete_entries(lifecycle_rep, tmp_path):
    panel = _panel(FakeState(lifecycle_rep), tmp_path)
    panel.handle_update(AUTH_UID, "/dashboard")
    panel.handle_update(AUTH_UID, "/closeall")
    panel.handle_update(STRANGER_UID, "/dashboard")
    entries = panel.audit.read_entries()
    assert len(entries) == 3
    for e in entries:
        for field in ("ts", "ts_epoch", "user_id", "authorized",
                      "command", "args", "result", "detail"):
            assert field in e, field
    ok, confirm, refused = entries
    assert ok["user_id"] == AUTH_UID and ok["authorized"] is True
    assert ok["command"] == "dashboard" and ok["result"] == "ok"
    assert confirm["command"] == "closeall"
    assert confirm["result"] == "confirmation_required"
    assert refused["user_id"] == STRANGER_UID
    assert refused["authorized"] is False
    assert refused["result"] == "refused_unauthorized"
    # The log file itself is plain JSONL on disk (persisted, not memory).
    assert (tmp_path / "telegram_audit.jsonl").exists()


# ------------------------------------------------------- 12b. notifications
def _fill_msg(kind="open", **over):
    p = {"symbol": "BTCUSDT", "ts": 71, "kind": kind, "side": 1,
         "qty": 5.0, "filled_qty": 5.0, "avg_price": 100.025,
         "price": 100.025, "fee": 0.2, "slippage_bps": 2.5,
         "reason": "target", "pnl": 2.1}
    p.update(over)
    return new_message("execution", TOPIC_FILL, p, ts=71.0)


def test_bridge_translates_fills_veto_halt_opportunity_anomaly():
    notifier = PanelNotifier()
    bridge = PanelEventBridge(notifier)
    bridge.handle_message(_fill_msg("open"))
    bridge.handle_message(_fill_msg("close", reason="stop", pnl=-2.0))
    assert len(notifier.buf) == 2
    kinds = [k for k, _ in notifier.buf]
    assert kinds == ["entry", "exit"]
    assert "SIMULATED TRADE OPENED" in notifier.buf[0][1]
    assert "stop" in notifier.buf[1][1]
    # Veto + halt -> risk warnings.
    bridge.handle_message(new_message(
        "survivor", TOPIC_VETO,
        {"symbol": "BTCUSDT", "ts": 80, "action": "BUY",
         "reason": "daily loss limit"}, ts=80.0))
    bridge.handle_message(new_message(
        "survivor", TOPIC_RISK_HALT,
        {"halted": True, "reason": "max drawdown"}, ts=81.0))
    assert [k for k, _ in notifier.buf] == ["entry", "exit", "risk", "risk"]
    assert "vetoed" in notifier.buf[2][1]
    assert "HALTED" in notifier.buf[3][1]
    # Evaluated candidate above the ARBITER gate -> opportunity;
    # below it -> silence (no invented signal).
    bridge.handle_message(new_message(
        "evaluator", TOPIC_EVALUATED,
        {"symbol": "BTCUSDT", "ts": 82, "detector_type": "liquidity_imbalance",
         "evaluation": {"p_calibrated": 0.9, "expected_return_bps": 23.5,
                        "risk_reward": 1.6}}, ts=82.0))
    bridge.handle_message(new_message(
        "evaluator", TOPIC_EVALUATED,
        {"symbol": "BTCUSDT", "ts": 83, "detector_type": "liquidity_imbalance",
         "evaluation": {"p_calibrated": 0.4, "expected_return_bps": 0.5,
                        "risk_reward": 0.8}}, ts=83.0))
    assert [k for k, _ in notifier.buf].count("opportunity") == 1
    assert "NEW OPPORTUNITY" in notifier.buf[-1][1]
    # High-severity detector firing -> anomaly; routine type -> silence.
    bridge.handle_message(new_message(
        "hunter", TOPIC_OPPORTUNITY,
        {"symbol": "BTCUSDT", "ts": 84, "detector_type": "liquidation_cascade",
         "score": 0.95, "direction_hint": "DOWN"}, ts=84.0))
    bridge.handle_message(new_message(
        "hunter", TOPIC_OPPORTUNITY,
        {"symbol": "BTCUSDT", "ts": 85, "detector_type": "liquidity_imbalance",
         "score": 0.8, "direction_hint": "UP"}, ts=85.0))
    assert [k for k, _ in notifier.buf].count("anomaly") == 1
    assert "liquidation_cascade" in notifier.buf[-1][1]
    # Daily loss report -> daily notification.
    rep = build_daily_report(0, [], monitor=None, actions=[])
    bridge.handle_message(new_message(
        "loss", TOPIC_LOSS_REPORT, rep, ts=86.0))
    assert notifier.buf[-1][0] == "daily"
    assert "LOSS REPORT" in notifier.buf[-1][1]


def test_notifier_rate_limits_hold_and_counts():
    clock = FakeClock()
    notifier = PanelNotifier(clock=clock)
    for _ in range(5):
        assert notifier.put("opportunity", "opp")
    assert not notifier.put("opportunity", "opp")  # 6th: over the 5/60s limit
    assert notifier.dropped_rate_limited == 1
    assert notifier.queued() == 5
    # Other kinds are unaffected by the opportunity bucket.
    assert notifier.put("entry", "entry")
    # After the window, the bucket refills.
    clock.advance(61)
    assert notifier.put("opportunity", "opp")


def test_notifier_drain_retries_and_never_loses_on_outage():
    async def _scenario():
        transport = MockTransport()
        notifier = PanelNotifier()

        async def _send(kind, text):
            # drain_once speaks (kind, text); the transport speaks
            # (chat_id, text) — the panel's run_panel adapts the same way.
            await transport.send(AUTH_UID, text)

        notifier.put("entry", "trade opened 1")
        notifier.put("exit", "trade closed 1")
        notifier.put("risk", "halted")
        # Transport down: nothing sent, nothing lost, order kept.
        transport.down = True
        sent, failed = await notifier.drain_once(_send)
        assert (sent, failed) == (0, 1)
        assert notifier.queued() == 3
        assert transport.sent == []
        # Transport back: everything drains, in order, exactly once.
        transport.down = False
        sent, failed = await notifier.drain_once(_send)
        assert (sent, failed) == (3, 0)
        assert notifier.queued() == 0
        assert [t for _, t in transport.sent] == [
            "trade opened 1", "trade closed 1", "halted"]
        assert notifier.sent == 3
    _run(_scenario())


def test_notifier_queue_overflow_drops_oldest_and_counts():
    notifier = PanelNotifier(maxlen=3)
    for i in range(4):
        assert notifier.put("entry", f"m{i}")
    assert notifier.dropped_overflow == 1
    assert [t for _, t in notifier.buf] == ["m1", "m2", "m3"]


# ------------------------------------------------------- 12d. outage resilience
def test_outage_mid_run_engine_keeps_trading_queue_drains(tmp_path):
    """Kill the Telegram transport mid-run: the engine keeps trading
    (ticks advance, the position opens), notifications queue, and on
    reconnect the queue drains exactly once. Zero crashes."""
    async def _scenario():
        rt = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)
        provider = RuntimeStateProvider(rt)
        panel = TelegramPanel(provider, authorized_user_ids={AUTH_UID},
                              audit_path=tmp_path / "telegram_audit.jsonl")
        transport = MockTransport()
        bridge = PanelEventBridge(panel.notifier)
        bridge.attach(rt.bus)
        stop = asyncio.Event()
        bridge_task = asyncio.create_task(bridge.run(stop))
        panel_task = asyncio.create_task(
            run_panel(panel, transport, stop))
        await rt.orch.start()
        ticks_down_start = ticks_down_end = None
        try:
            # Short run: ticks 0..80 (position opens at 71, still open
            # at 80 — the time exit at 101 is covered elsewhere).
            for tick in _relay_ticks()[:81]:
                if tick.ts == 70:
                    _inject_buy(rt, 70)
                if tick.ts == 72:
                    # Kill Telegram mid-run (after the fill at 71).
                    transport.down = True
                    ticks_down_start = rt.ticks
                if tick.ts == 80:
                    ticks_down_end = rt.ticks
                await rt._step_tick(rt.symbol, tick)
                await asyncio.sleep(0)
            # Engine kept trading while Telegram was down.
            assert ticks_down_start is not None and ticks_down_end is not None
            assert ticks_down_end > ticks_down_start
            assert rt.ticks == 81
            # The entry fill happened during the run; its notification
            # is queued (transport down), not lost. Give the bridge a
            # moment to translate the queued fill.
            for _ in range(50):
                if panel.notifier.queued() >= 1:
                    break
                await asyncio.sleep(0.1)
            assert panel.notifier.queued() >= 1
            assert any("SIMULATED TRADE OPENED" in t
                       for _, t in panel.notifier.buf)
            assert transport.sent == []
            # Reconnect: the queue drains exactly once.
            transport.down = False
            for _ in range(100):
                if panel.notifier.queued() == 0:
                    break
                await asyncio.sleep(0.1)
            assert panel.notifier.queued() == 0
            assert any("SIMULATED TRADE OPENED" in t
                       for _, t in transport.sent)
            assert len([t for _, t in transport.sent
                        if "SIMULATED TRADE OPENED" in t]) == 1
        finally:
            stop.set()
            for task in (bridge_task, panel_task):
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            await rt.stop()
        rep = rt.report()
        assert rep["n_trades"] == 0  # position still open at tick 80
        assert rep["position"] is not None
        assert rep["n_fills"] >= 1
    _run(_scenario())


# ------------------------------------------------------- 12a/12c. real-runtime control
def test_pause_resume_closeall_on_real_runtime(tmp_path):
    """ /pause + /resume map to the typed risk.control halt/resume;
    confirmed /closeall halts AND closes the open position through
    the normal execution close path (ledger reason manual_close_all).
    SYNTHETIC (hand-built ticks, planted edge)."""
    async def _scenario():
        rt = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)
        provider = RuntimeStateProvider(rt)
        panel = TelegramPanel(provider, authorized_user_ids={AUTH_UID},
                              audit_path=tmp_path / "telegram_audit.jsonl")
        await rt.orch.start()
        try:
            # Drive to tick 72: position open (fill at 71).
            for tick in _relay_ticks():
                if tick.ts == 70:
                    _inject_buy(rt, 70)
                await rt._step_tick(rt.symbol, tick)
                if tick.ts == 72:
                    break
            assert rt.report()["position"] is not None
            # /pause -> risk.control halt on the next tick.
            assert "PAUSED" in panel.handle_update(AUTH_UID, "/pause")
            await rt._step_tick(rt.symbol, _tick(73, mid=100.0))
            assert rt.survivor.sv.halted is True
            # /resume -> manual resume on the next tick.
            assert "Resume requested" in panel.handle_update(AUTH_UID, "/resume")
            await rt._step_tick(rt.symbol, _tick(74, mid=100.0))
            assert rt.survivor.sv.halted is False
            # Confirmed /closeall: halt + close on the next tick.
            code = _extract_code(panel.handle_update(AUTH_UID, "/closeall"))
            reply = panel.handle_update(AUTH_UID, f"/confirm {code}")
            assert "CLOSEALL confirmed" in reply
            # The close request is delivered during the next tick's pump
            # and the close executes on the first snapshot processed
            # after it — the bus delivers concurrently within a round,
            # so allow two ticks (still the next market tick(s)).
            await rt._step_tick(rt.symbol, _tick(75, mid=100.0))
            await rt._step_tick(rt.symbol, _tick(76, mid=100.0))
            rep = rt.report()
            assert rep["position"] is None
            assert rep["n_trades"] == 1
            assert rep["ledger"][0]["reason"] == "manual_close_all"
            assert rep["halted"] is True  # closeall halts new entries
            closes = [f for f in rep["fills"] if f["kind"] == "close"]
            assert len(closes) == 1
            assert closes[0]["reason"] == "manual_close_all"
            # SURVIVOR tracked the close fill (its position book is flat).
            assert rt.survivor.sv.positions == {}
        finally:
            await rt.stop()
    _run(_scenario())


def test_shutdown_flag_stops_runtime_after_current_tick(tmp_path):
    async def _scenario():
        rt = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)
        provider = RuntimeStateProvider(rt)
        panel = TelegramPanel(provider, authorized_user_ids={AUTH_UID},
                              audit_path=tmp_path / "telegram_audit.jsonl")
        code = _extract_code(panel.handle_update(AUTH_UID, "/shutdown"))
        assert "SHUTDOWN confirmed" in panel.handle_update(
            AUTH_UID, f"/confirm {code}")
        assert provider.shutdown_requested is True
        # The run loop stops after the current tick (not mid-tick).
        rep = await _drive(rt, _flat_ticks(10))
        assert rep["ticks"] == 1
        assert rep["shutdown_requested"] is True
    _run(_scenario())


# ------------------------------------------------------- 12e. prop-firm wiring
def _tight_rules_file(tmp_path):
    """Per-symbol cap 50%: the lifecycle order (~$600 notional on
    $1000 equity) trips it; every other rule is at its default."""
    path = tmp_path / "tight.json"
    path.write_text(json.dumps({
        "position_limits": {"enabled": True, "max_symbol_notional": 0.5,
                            "max_total_notional": 1.5,
                            "max_open_positions": 3}}))
    return path


def test_propfirm_blocks_survivor_approved_order(tmp_path):
    """Adapter AFTER SURVIVOR: SURVIVOR approves 6.0, the adapter
    vetoes on the per-symbol cap — zero fills, veto reason names the
    prop-firm rule. SYNTHETIC."""
    rt = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100,
                      propfirm_config=_tight_rules_file(tmp_path))
    rep = _run(_drive(rt, _lifecycle_ticks(), inject_ts=70))
    assert rep["n_trades"] == 0
    assert rep["n_fills"] == 0
    assert rep["position"] is None
    assert rep["propfirm_configured"] is True
    pf = rep["propfirm"]
    assert pf["n_checked"] == 1 and pf["n_blocked"] == 1
    assert rt.propfirm is not None
    assert len(rt.propfirm.blocked_trades) == 1
    assert "per-symbol" in rt.propfirm.blocked_trades[0]["reason"]


def test_propfirm_passes_example_template_order(tmp_path):
    """With the EXAMPLE template the same order passes the adapter
    (60% notional < 100% cap, 0.6x < 3x leverage) and trades. The
    challenge verdict is 'failed' — but only on the 1-day consistency
    property (one winning day = 100% of profit on a 1-day run), not on
    any rule the adapter enforced on the order."""
    example = Path(__file__).resolve().parent.parent / "config" / \
        "propfirm_example.yaml"
    rt = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100,
                      propfirm_config=example)
    rep = _run(_drive(rt, _lifecycle_ticks(), inject_ts=70))
    assert rep["n_trades"] == 1
    assert rep["ledger"][0]["reason"] == "target"
    assert rep["propfirm"]["n_checked"] == 1
    assert rep["propfirm"]["n_blocked"] == 0
    assert rep["propfirm"]["verdict"] == "failed"
    assert rep["propfirm"]["consistency"]["violated"] is True


def test_propfirm_never_unblocks_survivor_veto(tmp_path):
    """SURVIVOR halted: the adapter is never even consulted
    (n_checked stays 0) and the veto reason is SURVIVOR's, verbatim."""
    async def _scenario():
        rt = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100,
                          propfirm_config=_tight_rules_file(tmp_path))
        await rt.orch.start()
        try:
            rt.survivor.manual_halt("test halt", actor="test")
            assert rt.survivor.sv.halted is True
            for tick in _lifecycle_ticks():
                if tick.ts == 70:
                    _inject_buy(rt, 70)
                await rt._step_tick(rt.symbol, tick)
            rep = rt.report()
            assert rep["n_trades"] == 0 and rep["n_fills"] == 0
            assert rt.propfirm.n_checked == 0
            assert rt.propfirm.n_blocked == 0
        finally:
            await rt.stop()
    _run(_scenario())


def test_propfirm_disabled_by_default(tmp_path):
    rt = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100)
    assert rt.propfirm is None
    rep = _run(_drive(rt, _lifecycle_ticks(), inject_ts=70))
    assert rep["propfirm"] is None
    assert rep["propfirm_configured"] is False
    assert rep["n_trades"] == 1


def test_propfirm_state_survives_relay(tmp_path):
    """Adapter state (checked/blocked counts) persists across a relay
    restart on the same state dir + config."""
    cfg = _tight_rules_file(tmp_path)
    rt = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100,
                      propfirm_config=cfg)
    _run(_drive(rt, _lifecycle_ticks(), inject_ts=70))
    assert rt.propfirm.n_blocked == 1
    rt2 = PaperRuntime(mode="ticks", state_dir=tmp_path, warmup_labels=100,
                       propfirm_config=cfg)
    assert rt2.propfirm.n_checked == 1
    assert rt2.propfirm.n_blocked == 1
    assert len(rt2.propfirm.blocked_trades) == 1
    _run(rt2.stop())


# ------------------------------------------------------- provider reads on a real runtime
def test_provider_reads_real_runtime_state(tmp_path):
    """RuntimeStateProvider surfaces live agent state (skill table,
    feed health, loss summary, prop-firm status) — no fabricated
    values: the skill table comes from the QUANT engine itself."""
    rt = PaperRuntime(mode="synthetic", state_dir=tmp_path, synthetic_n=50)
    _run(rt.run())
    provider = RuntimeStateProvider(rt)
    table = provider.skill_table()
    assert set(table) == {"very_short", "short", "intraday", "multi_hour"}
    for row in table.values():
        assert "monitor" in row and "skill_cal" in row
    assert provider.propfirm_status() is None
    assert provider.loss_summary()["size_multiplier"] == 1.0
    assert provider.current_event_day() is not None
    snap = provider.market_snapshot()
    assert snap["available"] is True and snap["mid"] is not None
    assert provider.feed_health()["BTCUSDT"]["data_ok"] is True
