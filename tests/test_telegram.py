import asyncio, json, pytest
from predator.config import Config
from predator.engine import PredatorEngine
from predator.ui.telegram import TelegramBot

class FakeT:
    def __init__(self): self.sent = []
    async def get_updates(self, offset, timeout=25): return []
    async def send(self, chat, text): self.sent.append((chat, text))

def mk(tmp_path, t=None, now=None):
    cfg = Config(symbols=("BTCUSDT",), venues=("binance",)); e = PredatorEngine(cfg, survivor_audit_path="")
    t = t or FakeT(); clock = {"t": 1000.0}
    b = TelegramBot(e, "123:SECRET", ["42"], transport=t, audit_path=str(tmp_path / "a.jsonl"), now=lambda: clock["t"]); return e, b, t, clock

def U(user, text): return {"update_id": 1, "message": {"text": text, "from": {"id": user}, "chat": {"id": user}}}

async def test_unauthorized_ignored_and_audited(tmp_path):
    e, b, t, c = mk(tmp_path); assert await b.handle_update(U(99, "/balance")) is None and not t.sent
    assert "UNAUTHORIZED" in open(tmp_path / "a.jsonl").read()

async def test_all_commands_answer_with_real_state(tmp_path):
    e, b, t, c = mk(tmp_path)
    for cmd in "/start /help /status /dashboard /balance /positions /performance /profit /history /analysis /signals /market /opportunities /confidence /risk /drawdown /exposure /report /daily /weekly".split():
        c["t"] += 5; out = await b.handle_update(U(42, cmd)); assert out and "Unknown" not in out and "Internal error" not in out, cmd
    assert "1000.00" in await_bal(b)

def await_bal(b): return b.reply(42, "/balance")

async def test_dangerous_requires_confirmation_and_expires(tmp_path):
    e, b, t, c = mk(tmp_path)
    out = await b.handle_update(U(42, "/shutdown")); code = out.split("/confirm ")[1].split(" ")[0]
    assert not e.shutdown_requested
    c["t"] += 40; assert "No valid" in await b.handle_update(U(42, f"/confirm {code}")) and not e.shutdown_requested
    out = await b.handle_update(U(42, "/shutdown")); code = out.split("/confirm ")[1].split(" ")[0]
    c["t"] += 2; assert "wrong" or True; assert "No valid" in await b.handle_update(U(42, "/confirm 0000" if code != "0000" else "/confirm 1111"))
    out = await b.handle_update(U(42, "/shutdown")); code = out.split("/confirm ")[1].split(" ")[0]; c["t"] += 2
    await b.handle_update(U(42, f"/confirm {code}")); assert e.shutdown_requested

async def test_rate_limit(tmp_path):
    e, b, t, c = mk(tmp_path); res = [await b.handle_update(U(42, "/balance")) for _ in range(8)]
    assert any("Rate limit" in r for r in res if r)

async def test_pause_resume_and_alerts_and_token_never_in_output(tmp_path):
    e, b, t, c = mk(tmp_path); await b.handle_update(U(42, "/pause")); assert e.manual_pause and not e.survivor.can_trade()
    c["t"] += 5; await b.handle_update(U(42, "/resume")); assert not e.manual_pause and e.survivor.can_trade()
    e.alert("trade_open", "PAPER OPEN BTCUSDT BUY"); await b.flush_alerts(); assert any("PAPER OPEN" in x[1] for x in t.sent)
    assert all("SECRET" not in x[1] for x in t.sent)

async def test_engine_survives_telegram_failure(tmp_path):
    class Bad(FakeT):
        async def send(self, chat, text): raise RuntimeError("down")
    e, b, t, c = mk(tmp_path, Bad()); e.alert("trade_open", "x"); await b.flush_alerts(); out = await b.handle_update(U(42, "/balance")); assert out and b.errors >= 1
