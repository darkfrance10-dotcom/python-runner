import json
from predator.config import Config
from predator.risk.survivor import Survivor, Intent, AuditLog, ACTIVE, PAUSED, HALTED

CFG = Config()


def mk(tmp_path): return Survivor(CFG, audit_path=str(tmp_path / "a.jsonl"))


def test_drawdown_halts_and_requires_force(tmp_path):
    s = mk(tmp_path); s.update(0, 1000, {})
    acts = s.update(10, 890, {"BTCUSDT": 500})
    assert "FLATTEN" in acts and "HALT" in acts and s.state == HALTED
    ok, r, q = s.check(11, Intent("BTCUSDT", "BUY", 1, 100, 99), 890, {}); assert not ok
    assert s.resume(20, "u")[0] is False and s.resume(20, "u", force=True)[0] is True


def test_daily_loss_pause_auto_resumes_next_utc_day(tmp_path):
    s = mk(tmp_path); s.update(1000, 1000, {}); acts = s.update(1100, 960, {})
    assert "PAUSE" in acts and s.state == PAUSED
    s.update(86400 + 5, 960, {}); assert s.state == ACTIVE


def test_sizing_exposure_and_correlation_limits(tmp_path):
    s = mk(tmp_path); s.update(0, 1000, {})
    ok, r, q = s.check(1, Intent("BTCUSDT", "BUY", 1000, 100, 99.5), 1000, {})
    assert ok and abs(q - 10.0) < 1e-9          # risk 0.5% of 1000 = $5 over $0.5 stop distance
    ok, r, q = s.check(2, Intent("ETHUSDT", "BUY", 1000, 100, 99.5), 1000, {"BTCUSDT": 1100.0})
    assert ok and q * 100 <= 1000 * 1.2 - 1100 + 1e-6 or not ok     # correlated same-direction cap
    ok, r, q = s.check(3, Intent("SOLUSDT", "BUY", 5, 100, 99), 1000, {"BTCUSDT": 600, "ETHUSDT": 600}); assert not ok   # max positions (2)


def test_vetoes_data_vol_liquidity(tmp_path):
    s = mk(tmp_path); s.update(0, 1000, {}); it = Intent("BTCUSDT", "BUY", 1, 100, 99)
    assert not s.check(1, it, 1000, {}, ctx={"stale": True})[0]
    assert not s.check(1, it, 1000, {}, ctx={"data_quality": 0.3})[0]
    assert not s.check(1, it, 1000, {}, ctx={"sigma_ratio": 5})[0]
    assert not s.check(1, it, 1000, {}, ctx={"depth_ratio": 0.1})[0]


def test_abnormal_execution_cost_pauses(tmp_path):
    s = mk(tmp_path); s.update(0, 1000, {})
    for i in range(8): s.update(i + 1, 1000, {}, exec_slip_bps=20.0)
    assert s.state == PAUSED and "execution cost" in s.reason


def test_audit_hash_chain_tamper_evident(tmp_path):
    s = mk(tmp_path); s.update(0, 1000, {}); s.update(5, 880, {})
    p = str(tmp_path / "a.jsonl"); assert AuditLog.verify(p)[0]
    lines = open(p).read().splitlines(); rec = json.loads(lines[0]); rec["data"]["tamper"] = 1; lines[0] = json.dumps(rec)
    open(p, "w").write("\n".join(lines) + "\n"); assert not AuditLog.verify(p)[0]
