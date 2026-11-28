"""Stage 13 tests: hardening regressions (Parts 15 + 18).

- The operator close-all request survives a relay restart (Stage 12
  deferred item, FIXED in Stage 13): the flag is persisted in the
  execution state, a reloaded agent still holds it, and the close
  executes on the next snapshot tick after the reload.
- No secrets in the tree: the scan that Stage 0 / Stage 13 ran by hand
  is now a test, so a future commit cannot smuggle a token in. Only
  env-var names (``TELEGRAM_BOT_TOKEN`` etc.) and clearly-fake test
  values are allowed; a real BotFather-shaped token anywhere in
  ``predator/`` (plus the repo workflows and ``predator/config/``)
  fails the suite.

No real network anywhere. Cwd-independent (``Path(__file__)`` only)
and proxy-proof (conftest sanitizer). All market results are
SYNTHETIC (deterministic books) and labeled as such.
"""
import asyncio
import re
from pathlib import Path

from core.agents import ExecutionAgent
from core.agents.bus import MessageBus
from core.agents.messages import TOPIC_SNAPSHOT, new_message
from core.config import Config
from core.execution_engine import BookView
from data.state_store import StateStore


def _run(coro):
    return asyncio.run(coro)


def _book5(mid=100.0, ts=0):
    bids = tuple((mid - 0.005 - i * 0.01, 5.0) for i in range(5))
    asks = tuple((mid + 0.005 + i * 0.01, 5.0) for i in range(5))
    return BookView(ts=ts, bids=bids, asks=asks, buy_vol=5.0, sell_vol=5.0)


def _snap(ts, book, symbol="BTCUSDT"):
    return new_message("radar", TOPIC_SNAPSHOT, {
        "symbol": symbol, "ts": ts, "mid": book.mid,
        "bids": [list(l) for l in book.bids],
        "asks": [list(l) for l in book.asks],
        "buy_vol": book.buy_vol, "sell_vol": book.sell_vol,
        "spread_bps": 1.0,
        "feed": {"symbol": symbol, "data_ok": True, "staleness_s": 0.0,
                 "n_events": 1, "gaps": 0}}, ts=float(ts))


# ------------------------------------------------- close-request persistence
def test_close_request_survives_relay(tmp_path):
    """Stage 13 fix: a close-all request requested before a restart is
    still pending in a fresh agent on the same state store."""
    store = StateStore(str(tmp_path / "state.db"))
    agent = ExecutionAgent(store=store, name="paper")
    agent.request_close_all(actor="operator", reason="test close")
    assert agent.close_all_status()["close_requested"] is True
    reloaded = ExecutionAgent(store=store, name="paper")
    assert reloaded._close_requested == {
        "actor": "operator", "reason": "test close"}


def test_close_request_executes_after_relay(tmp_path):
    """Stage 13 fix, end to end: position open + close requested,
    restart, next snapshot tick closes it through the normal
    ``manual_close_all`` path (same ledger entry as a stop exit)."""
    store = StateStore(str(tmp_path / "state.db"))
    bus = MessageBus()
    agent = ExecutionAgent(bus=bus, store=store, name="paper")
    agent.acct.open_filled(side=1, qty=2.0, price=100.0,
                           fee_rate=Config().taker_fee, ts=10,
                           stop=99.75, target=100.40)
    agent.request_close_all(actor="operator", reason="test close")
    agent.save()
    assert agent.acct.pos is not None
    # Relay: fresh agent on the same store, same bus contract.
    reloaded = ExecutionAgent(bus=bus, store=store, name="paper")
    assert reloaded.acct.pos is not None
    assert reloaded._close_requested is not None
    _run(reloaded.on_message(_snap(11, _book5(mid=100.0, ts=11))))
    assert reloaded.acct.pos is None
    assert reloaded._close_requested is None
    closes = [f for f in reloaded.fills
              if f.get("reason") == "manual_close_all"]
    assert len(closes) == 1 and closes[0]["qty"] == 2.0
    # The cleared flag is persisted too: a second reload does not
    # re-execute an already-served close.
    again = ExecutionAgent(bus=bus, store=store, name="paper")
    assert again._close_requested is None
    assert again.acct.pos is None


def test_close_request_without_position_is_harmless_after_relay(tmp_path):
    """A persisted close request with no open position closes nothing
    and clears itself on the next snapshot tick."""
    store = StateStore(str(tmp_path / "state.db"))
    agent = ExecutionAgent(store=store, name="paper")
    agent.request_close_all(actor="operator", reason="test close")
    reloaded = ExecutionAgent(bus=MessageBus(), store=store, name="paper")
    _run(reloaded.on_message(_snap(11, _book5(mid=100.0, ts=11))))
    assert reloaded._close_requested is None
    assert reloaded.fills == []


# ------------------------------------------------------------ secrets scan
# A real BotFather token is "<digits>:<30+ base64url chars>". The
# allowlist is exactly: env-var NAMES (never a value), the placeholder
# in .env.example (no digits, no colon — not token-shaped), and the
# clearly-fake test values ("SECRET", "fake-token-for-test-only",
# "123456:" + "A" * 35 built at runtime, never as a literal).
_TOKEN_RE = re.compile(r"[0-9]{9}:[A-Za-z0-9_-]{30,}")
_SECRET_ASSIGN_RE = re.compile(
    r"(api[_-]?key|password|passwd|private[_-]?key|client[_-]?secret)"
    r"\s*[:=]\s*['\"][^'\"]{8,}['\"]", re.IGNORECASE)
_PEM_RE = re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")


def _scan_roots():
    here = Path(__file__).resolve()
    predator = here.parent.parent
    repo = predator.parent
    roots = [predator, repo / ".github" / "workflows"]
    return predator, roots


def test_no_secrets_in_tree():
    predator, roots = _scan_roots()
    hits = []
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix in (".pyc",) or "__pycache__" in path.parts:
                continue
            if path.suffix not in (".py", ".md", ".txt", ".yaml", ".yml",
                                   ".json", ".example", ".ini", ".toml"):
                continue
            text = path.read_text(errors="ignore")
            for label, rx in (("bot-token", _TOKEN_RE),
                              ("secret-assignment", _SECRET_ASSIGN_RE),
                              ("private-key", _PEM_RE)):
                if rx.search(text):
                    hits.append(f"{path.relative_to(predator.parent)}: {label}")
    assert hits == [], f"secret patterns found: {hits}"


def test_env_example_token_is_placeholder_not_real():
    """The .env.example token value must never be token-shaped:
    no digits, no colon — a placeholder, not a credential."""
    predator, _ = _scan_roots()
    example = predator / ".env.example"
    assert example.exists()
    for line in example.read_text().splitlines():
        if line.startswith("TELEGRAM_BOT_TOKEN="):
            value = line.split("=", 1)[1].strip()
            assert not _TOKEN_RE.search(value), "real token in .env.example"
            assert ":" not in value and not any(c.isdigit() for c in value), (
                "token value in .env.example is not a plain placeholder")


def test_telegram_audit_log_is_gitignored():
    """Stage 13 fix: the audit log (user ids + command history) must
    never be committable. The repo .gitignore must cover it."""
    predator, _ = _scan_roots()
    gitignore = (predator.parent / ".gitignore").read_text()
    assert "telegram_audit.jsonl" in gitignore
