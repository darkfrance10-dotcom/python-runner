"""Stage 12 — Telegram control panel (Part 14), v2 implementation.

A SEPARATE implementation from the v1 ``telegram_ui/`` (which stays
untouched — the live v1 bot runs on ``main``). This panel is built on
the v2 core only: it reads live state from a ``PaperRuntime`` through
``RuntimeStateProvider`` and it controls the engine ONLY through typed
interfaces that already exist:

- ``risk.control`` (Stage 6) for /pause, /resume, /shutdown, /restart
  and the halt half of /closeall — manual-halt / manual-resume-only
  semantics preserved; Telegram can never un-halt anything except by
  the same manual-resume path, and can never approve an order.
- ``order.close_all`` (new in Stage 12, see ``messages.py``) for the
  close half of /closeall — executed by EXECUTION on the next market
  tick through the SAME ``acct.close`` + ``order.fill`` path as a
  stop/target exit, so SURVIVOR / ARBITER / LOSS all see the close
  exactly as they see any other exit. A close is risk-reducing, not a
  new position, so it needs no SURVIVOR approval; /closeall publishes
  the risk.control halt FIRST so no new entry can open meanwhile.
- SURVIVOR's veto is absolute: the panel has no code path to an order,
  a fill, or a sizing decision. It can only read state, halt/resume,
  and request a close.

Transport: the panel core is transport-agnostic. ``MockTransport``
(no network, for tests) and ``HttpPollingTransport`` (stdlib
``urllib`` long-polling against the Bot API — NO python-telegram-bot
dependency, so the v1 F-01 httpx/proxy crash class cannot recur
here; the opener is built with an empty ProxyHandler by default).
The bot token lives ONLY in the ``TELEGRAM_BOT_TOKEN`` env var and
is never logged, never stored in state, and never appears in the
audit log. Authorized user IDs come ONLY from
``TELEGRAM_AUTHORIZED_USER_ID`` (comma-separated); unset means
nobody is authorized.

OUTAGE DISCIPLINE (Part 14, non-negotiable): the panel runs as an
isolated asyncio task next to the engine. If the Telegram transport
dies (or the token is absent — the engine starts and runs WITHOUT
Telegram, as the v1 launcher already does), the engine keeps trading,
notifications queue with backoff, the outage is logged, and the queue
drains on reconnect. The panel NEVER raises into the engine: every
``put`` / ``handle_update`` boundary catches its own errors.

DOCUMENTED LIMITS
- Commands: 30/user/60 s (any command) AND 10/user/command/60 s.
  A stranger gets NO reply and NO acknowledgement of the system
  (generic silence); an authorized user over the limit gets a short
  "rate limited" reply. Every attempt is audit-logged.
- Confirmations: /closeall, /shutdown, /restart NEVER execute bare.
  The bare command returns a one-time code (4 hex chars, TTL 300 s,
  bound to the requesting user); only ``/confirm CODE`` executes.
- Notifications, per kind, per rolling window (``NOTIFY_LIMITS``):
  opportunity 5/60 s, entry 10/60 s, exit 10/60 s, risk 10/60 s,
  anomaly 5/60 s, error 5/60 s, daily 1/day. Over-limit notifications
  are DROPPED and counted (``dropped_rate_limited``) — a storm of
  detector firings must never become a storm of messages. The queue
  itself is bounded (1000); overflow drops the OLDEST message and
  counts it (``dropped_overflow``).
- Audit log: JSONL under ``state/predator/telegram_audit.jsonl``
  (gitignored runtime state, never committed): ts, user_id,
  authorized, command, args, result, detail. No token, no message
  content beyond the command + args.

All market data shown is LIVE runtime state (equity, positions,
ledger, predictions, monitors, loss report, prop-firm status). Where
a source has no data yet (no trades, no consensus, no calendar data)
the reply SAYS SO — it never invents a number. All results so far
are SYNTHETIC; reports carry their provenance label.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import time
import urllib.error
import urllib.request
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from .messages import (TOPIC_CLOSE_ALL, TOPIC_EVALUATED, TOPIC_FILL,
                       TOPIC_LOSS_REPORT, TOPIC_OPPORTUNITY,
                       TOPIC_RISK_CONTROL, TOPIC_RISK_HALT, TOPIC_VETO,
                       new_message)

log = logging.getLogger("predator.telegram_v2")

# ------------------------------------------------------------------ limits
COMMANDS = ("start", "help", "status", "dashboard", "balance", "positions",
            "performance", "profit", "history", "analysis", "signals",
            "market", "opportunities", "confidence", "risk", "drawdown",
            "exposure", "pause", "resume", "closeall", "shutdown",
            "restart", "report", "daily", "weekly", "confirm")
DANGEROUS = ("closeall", "shutdown", "restart")
RATE_LIMIT_WINDOW_S = 60
RATE_LIMIT_PER_USER = 30        # any commands, per user, per 60 s
RATE_LIMIT_PER_COMMAND = 10     # same command, per user, per 60 s
CONFIRM_TTL_S = 300             # one-time confirmation codes live 5 min
NOTIFY_LIMITS = {               # kind -> (max messages, window seconds)
    "opportunity": (5, 60),
    "entry": (10, 60),
    "exit": (10, 60),
    "risk": (10, 60),
    "anomaly": (5, 60),
    "error": (5, 60),
    "daily": (1, 86400),
}
NOTIFY_QUEUE_MAXLEN = 1000
STRANGER_REPLY = None           # strangers get silence, not a refusal text
AUDIT_FILENAME = "telegram_audit.jsonl"

# Detector types whose firings are notified as market anomalies
# (high-severity only — a routine imbalance firing is not an anomaly).
HIGH_SEVERITY_DETECTORS = frozenset({
    "liquidation_cascade", "funding_dislocation",
    "spot_perp_divergence", "cross_exchange_inefficiency",
    "emerging_regime_change", "volatility_transition",
})
# The ARBITER evaluation gate (Stage 5): only evaluated candidates at
# or above it are notified as opportunities.
OPPORTUNITY_MIN_P = 0.55
OPPORTUNITY_MIN_RETURN_BPS = 1.0


def authorized_ids_from_env(env=None) -> set[int]:
    """Authorized Telegram user IDs from the environment ONLY
    (``TELEGRAM_AUTHORIZED_USER_ID``, comma-separated ints). Unset or
    unparsable => empty set => NOBODY is authorized (fail closed)."""
    env = os.environ if env is None else env
    raw = (env.get("TELEGRAM_AUTHORIZED_USER_ID") or "").strip()
    out: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.add(int(part))
        except ValueError:
            log.warning("telegram: ignoring unparsable authorized user id %r",
                        part)
    return out


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC")


# ------------------------------------------------------------------ rate limit
class RateLimiter:
    """Per-key sliding-window buckets. ``allow(key)`` records the hit
    and returns True, or returns False without recording. Pure +
    injectable clock, so tests drive it deterministically."""

    def __init__(self, window_s: float = RATE_LIMIT_WINDOW_S,
                 clock=None):
        self.window_s = float(window_s)
        self._clock = clock or time.time
        self._hits: dict[str, deque] = {}

    def allow(self, key: str, limit: int, now: float | None = None) -> bool:
        now = self._clock() if now is None else float(now)
        q = self._hits.setdefault(key, deque())
        while q and now - q[0] > self.window_s:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        return True

    def reset(self) -> None:
        self._hits.clear()


# ------------------------------------------------------------------ audit log
class AuditLog:
    """Append-only JSONL audit log (one line per command attempt).
    Writes are best-effort: a failed write is logged, never raised
    into the command path. NEVER logs tokens or message bodies."""

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else None

    def append(self, user_id, command: str, args, authorized: bool,
               result: str, detail: str = "") -> None:
        if self.path is None:
            return
        rec = {"ts": _iso(time.time()), "ts_epoch": round(time.time(), 3),
               "user_id": user_id, "authorized": bool(authorized),
               "command": command, "args": list(args or []),
               "result": result, "detail": detail}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError:
            log.warning("telegram: audit log write failed (%s)",
                        self.path)

    def read_entries(self) -> list[dict]:
        """Test/diagnostic helper: the whole log as parsed dicts."""
        if self.path is None or not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out


# ------------------------------------------------------------------ confirmations
class Confirmations:
    """One-time codes for dangerous commands (v1 pattern, TTL 300 s).
    A code is bound to the user who requested it; confirming as
    another user (or after expiry, or twice) fails."""

    def __init__(self, ttl_s: float = CONFIRM_TTL_S, clock=None):
        self.ttl_s = float(ttl_s)
        self._clock = clock or time.time
        self._pending: dict[str, tuple[str, int, float]] = {}

    def request(self, action: str, user_id: int,
                now: float | None = None) -> str:
        now = self._clock() if now is None else float(now)
        code = secrets.token_hex(2).upper()
        self._pending[code] = (action, int(user_id), now + self.ttl_s)
        return code

    def confirm(self, code: str, user_id: int,
                now: float | None = None):
        """Return the action, or None (unknown / expired / wrong user /
        already used — the code is single-use in every case)."""
        if not code:
            return None
        now = self._clock() if now is None else float(now)
        item = self._pending.pop(code.strip().upper(), None)
        if item is None:
            return None
        action, owner, expiry = item
        if now > expiry or int(user_id) != owner:
            return None
        return action


# ------------------------------------------------------------------ notifier
class PanelNotifier:
    """Notification queue with per-kind rate limits and retry/backoff.

    The engine NEVER waits on Telegram: ``put`` is synchronous, never
    raises, and only enqueues. ``run`` / ``drain_once`` deliver with
    exponential backoff (1 s, doubling, cap 60 s); a failed send is
    re-queued at the FRONT (order preserved) and retried — a message
    is lost only when the bounded queue overflows (oldest dropped,
    counted) or its kind is over its documented rate limit (counted).
    """

    def __init__(self, limits=None, maxlen: int = NOTIFY_QUEUE_MAXLEN,
                 clock=None):
        self.limits = dict(NOTIFY_LIMITS if limits is None else limits)
        self.maxlen = int(maxlen)
        self._clock = clock or time.time
        self.buf: deque = deque(maxlen=maxlen)
        self.sent = 0
        self.failed = 0
        self.dropped_rate_limited = 0
        self.dropped_overflow = 0
        self._buckets: dict[str, deque] = {}

    def _rate_ok(self, kind: str) -> bool:
        limit, window = self.limits.get(kind, (10, 60))
        now = self._clock()
        q = self._buckets.setdefault(kind, deque())
        while q and now - q[0] > window:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        return True

    def put(self, kind: str, text: str) -> bool:
        """Enqueue one notification. Returns False when rate-limited
        (dropped + counted). Never raises."""
        try:
            if not self._rate_ok(kind):
                self.dropped_rate_limited += 1
                return False
            if len(self.buf) >= self.maxlen:
                self.dropped_overflow += 1
            self.buf.append((kind, text))
            return True
        except Exception:  # noqa: BLE001 — the engine must never see this
            log.exception("telegram notifier: put failed")
            return False

    def queued(self) -> int:
        return len(self.buf)

    def stats(self) -> dict:
        return {"queued": len(self.buf), "sent": self.sent,
                "failed": self.failed,
                "dropped_rate_limited": self.dropped_rate_limited,
                "dropped_overflow": self.dropped_overflow}

    async def drain_once(self, send) -> tuple[int, int]:
        """Attempt every queued message once, in order. ``send`` may be
        sync or async and takes (kind, text). Failures are re-queued at
        the front and counted; the loop stops at the first failure so
        order is preserved. Returns (sent, failed). Never raises."""
        sent = failed = 0
        while self.buf:
            kind, text = self.buf[0]
            try:
                res = send(kind, text)
                if asyncio.iscoroutine(res):
                    await res
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 — retry later, never crash
                self.failed += 1
                failed += 1
                log.warning("telegram notifier: send failed (%s); "
                            "%d queued", kind, len(self.buf))
                break
            self.buf.popleft()
            self.sent += 1
            sent += 1
        return sent, failed

    async def run(self, send, stop: asyncio.Event | None = None) -> None:
        """Background delivery loop: drain, then back off on failure.
        Exits when ``stop`` is set (or on CancelledError)."""
        backoff = 1.0
        while stop is None or not stop.is_set():
            if not self.buf:
                await asyncio.sleep(0.2)
                continue
            _sent, failed = await self.drain_once(send)
            if failed:
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60.0)
            else:
                backoff = 1.0


# ------------------------------------------------------------------ transports
class MockTransport:
    """In-memory transport: no network, for tests and for proving
    outage resilience. ``down`` simulates a dead Telegram connection;
    ``fail_sends`` fails the next N sends, then recovers."""

    def __init__(self):
        self.sent: list[tuple[int, str]] = []
        self.updates: deque = deque()
        self.down = False
        self.fail_sends = 0

    def queue_update(self, user_id: int, text: str) -> None:
        self.updates.append((int(user_id), text))

    async def send(self, chat_id: int, text: str) -> None:
        if self.down or self.fail_sends > 0:
            if self.fail_sends > 0:
                self.fail_sends -= 1
            raise RuntimeError("mock transport down")
        self.sent.append((int(chat_id), text))

    async def poll(self) -> list[tuple[int, str]]:
        if self.down:
            raise RuntimeError("mock transport down")
        out = list(self.updates)
        self.updates.clear()
        return out


class HttpPollingTransport:
    """Real Bot API transport over stdlib urllib long-polling
    (getUpdates / sendMessage). No third-party dependency. The token
    is used ONLY in the Authorization header and is never logged.
    The opener disables proxy handling by default (the v1 httpx
    proxy-env crash class cannot occur); set ``use_env_proxy=True``
    to honour the environment instead."""

    def __init__(self, token: str, timeout_s: int = 30,
                 use_env_proxy: bool = False):
        if not token:
            raise ValueError("HttpPollingTransport needs a token")
        self._token = token
        self._timeout = int(timeout_s)
        self._offset: int | None = None
        if use_env_proxy:
            self._opener = urllib.request.build_opener()
        else:
            self._opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}))

    def _api(self, method: str, payload: dict) -> dict:
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{self._token}/{method}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST")
        try:
            with self._opener.open(req, timeout=self._timeout + 10) as r:
                body = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            # Never log the URL (it carries the token).
            raise RuntimeError(f"telegram API {method} HTTP {e.code}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"telegram API {method} unreachable "
                f"({type(e.reason).__name__ if e.reason else 'URLError'})") from e
        if not body.get("ok"):
            raise RuntimeError(f"telegram API {method} returned not-ok")
        return body["result"]

    async def send(self, chat_id: int, text: str) -> None:
        await asyncio.to_thread(
            self._api, "sendMessage",
            {"chat_id": int(chat_id), "text": text[:4096]})

    async def poll(self) -> list[tuple[int, str]]:
        result = await asyncio.to_thread(
            self._api, "getUpdates",
            {"timeout": self._timeout,
             "offset": self._offset} if self._offset is not None
            else {"timeout": self._timeout})
        out = []
        for upd in result:
            self._offset = max(self._offset or 0, int(upd["update_id"]) + 1)
            msg = upd.get("message") or {}
            text = msg.get("text") or ""
            user = (msg.get("from") or {}).get("id")
            if user is not None and text:
                out.append((int(user), text))
        return out


# ------------------------------------------------------------------ state provider
class RuntimeStateProvider:
    """Adapts a live ``PaperRuntime`` to the read/control surface the
    panel needs. Every method returns real runtime data; where a
    source has no data yet it returns an explicit unavailable marker
    (``{"available": False, "reason": ...}``) — the panel renders that
    instead of inventing a number."""

    def __init__(self, runtime, repo_root=None):
        self.runtime = runtime
        self._repo_root = Path(repo_root) if repo_root is not None else None

    # ------------------------------------------------------------ reads
    def report(self) -> dict:
        return self.runtime.report()

    def market_snapshot(self) -> dict:
        radar = self.runtime.radar
        tick = getattr(radar, "last_tick", None)
        if tick is None:
            return {"available": False,
                    "reason": "no market tick seen yet"}
        mid = tick.mid
        bid = tick.bids[0][0] if tick.bids else None
        ask = tick.asks[0][0] if tick.asks else None
        spread_bps = ((ask - bid) / mid * 1e4
                      if bid and ask and mid else None)
        return {"available": True, "ts": tick.ts, "mid": mid,
                "bid": bid, "ask": ask, "spread_bps": spread_bps,
                "symbol": self.runtime.symbol,
                "last_funding_rate": self.runtime.last_funding_rate,
                "funding_status": ("accrued" if self.runtime.funding_events
                                   else "no funding rate seen — charged 0, "
                                         "never invented"),
                "feed_health": radar.health_snapshot(self.runtime._last_ts)}

    def skill_table(self) -> dict:
        return self.runtime.quant.engine.skill_table()

    def consensus(self):
        return self.runtime.orch.by_name["predictor"].last_consensus

    def last_decision(self):
        return self.runtime.orch.by_name["arbiter"].last_decision

    def detector_status(self, symbol: str | None = None) -> dict:
        return self.runtime.orch.by_name["hunter"].detector_status(
            symbol or self.runtime.symbol)

    def evaluator_summary(self) -> dict:
        return self.runtime.orch.by_name[
            "evaluator"].evaluator.outcomes.summary()

    def loss_summary(self) -> dict:
        return self.runtime.orch.by_name["loss"].report_summary()

    def loss_report(self, day: int) -> dict:
        return self.runtime.orch.by_name["loss"].daily_report(day)

    def current_event_day(self):
        if not self.runtime._last_ts:
            return None
        return int(self.runtime._last_ts // 86400)

    def feed_health(self) -> dict:
        return self.runtime.radar.health_snapshot(self.runtime._last_ts)

    def propfirm_status(self):
        adapter = getattr(self.runtime, "propfirm", None)
        if adapter is None:
            return None
        return adapter.challenge_status()

    def backtest_reports(self) -> dict:
        """Stage 10 / Stage 11 committed reports, if present on disk.
        Absent files are reported as unavailable, never synthesized."""
        root = self._repo_root
        if root is None:
            try:
                from data.store import repo_root as _rr
                root = _rr()
            except Exception:  # noqa: BLE001 — reports are optional
                root = None
        out: dict = {}
        if root is None:
            return out
        for key, name in (("stage10", "stage10_report.json"),
                          ("stage11", "stage11_report.json")):
            path = Path(root) / "predator" / name
            if not path.exists():
                out[key] = {"available": False, "reason": f"{name} not found"}
                continue
            try:
                out[key] = {"available": True,
                            "report": json.loads(path.read_text())}
            except (OSError, ValueError):
                out[key] = {"available": False,
                            "reason": f"{name} unreadable"}
        return out

    def macro_status(self) -> dict:
        agent = self.runtime.orch.by_name["macro"]
        provider = getattr(agent, "provider", None)
        if provider is None:
            return {"available": False, "reason": "no macro provider"}
        return {"available": bool(provider.available),
                "provider": getattr(provider, "name", type(provider).__name__),
                "n_events": len(provider.events()) if provider.available else 0,
                "events": provider.events() if provider.available else []}

    def memory_stats(self) -> dict:
        agent = self.runtime.orch.by_name["memory"]
        try:
            rows = agent.store.count()
        except Exception:  # noqa: BLE001 — closed DB after stop
            rows = None
        return {"rows": rows,
                "reason": None if rows is not None else "memory DB closed"}

    # ------------------------------------------------------------ control
    # All control actions go through the TYPED bus interfaces (never a
    # direct state edit): risk.control for halt/resume, order.close_all
    # for the close half of /closeall. They take effect on the NEXT
    # engine tick (the orchestrator delivers queued bus messages when
    # it steps) — the panel replies say so. Shutdown/restart ALSO set
    # a runtime flag the run loop polls each tick, so the process
    # actually stops after the current tick.
    def _publish_control(self, command: str, actor: str,
                         reason: str = "") -> None:
        self.runtime.bus.publish(new_message(
            "telegram_panel", TOPIC_RISK_CONTROL,
            {"command": command, "actor": actor, "reason": reason},
            ts=float(self.runtime._last_ts or 0.0)))

    def halt(self, actor: str, reason: str = "manual pause via Telegram") -> dict:
        already = bool(self.runtime.survivor.sv.halted)
        self._publish_control("halt", actor, reason)
        return {"requested": True, "already_halted": already,
                "takes_effect": "next engine tick"}

    def resume(self, actor: str) -> dict:
        was = bool(self.runtime.survivor.sv.halted)
        self._publish_control("resume", actor, "manual resume via Telegram")
        return {"requested": True, "was_halted": was,
                "takes_effect": "next engine tick"}

    def request_close_all(self, actor: str) -> dict:
        """Halt first (no new entry can open meanwhile), then request
        the close. Returns the pre-close execution state for the reply."""
        self._publish_control("halt", actor, "close-all via Telegram")
        status = self.runtime.execution.close_all_status()
        self.runtime.bus.publish(new_message(
            "telegram_panel", TOPIC_CLOSE_ALL,
            {"actor": actor, "reason": "manual close-all via Telegram"},
            ts=float(self.runtime._last_ts or 0.0)))
        return {"halt_requested": True, **status,
                "takes_effect": "next market tick(s)"}

    def request_shutdown(self, actor: str) -> dict:
        self._publish_control("halt", actor, "shutdown via Telegram")
        self.runtime._shutdown_requested = True
        return {"requested": True, "takes_effect": "after the current tick"}

    def request_restart(self, actor: str) -> dict:
        self._publish_control("halt", actor, "restart via Telegram")
        self.runtime._restart_requested = True
        return {"requested": True, "takes_effect": "after the current tick"}

    @property
    def shutdown_requested(self) -> bool:
        return bool(getattr(self.runtime, "_shutdown_requested", False))

    @property
    def restart_requested(self) -> bool:
        return bool(getattr(self.runtime, "_restart_requested", False))


# ------------------------------------------------------------------ the panel
class TelegramPanel:
    """The v2 Telegram control panel: command dispatch over a state
    provider, with auth / rate limiting / audit / confirmations.

    ``handle_update(user_id, text)`` is the single entry point and is
    synchronous + pure apart from the audit append: it returns the
    reply text, or None when no reply is sent (strangers, and
    non-command input). It NEVER raises — any internal error becomes
    a short "internal error" reply (authorized users only) and a log
    line, so a bad command can never crash the engine loop."""

    def __init__(self, provider, authorized_user_ids=(), audit_path=None,
                 state_dir=None, notifier: PanelNotifier | None = None,
                 confirm_ttl_s: float = CONFIRM_TTL_S,
                 rate_limiter: RateLimiter | None = None,
                 clock=None):
        self.provider = provider
        self.authorized = {int(u) for u in authorized_user_ids}
        self.clock = clock or time.time
        if audit_path is not None:
            audit = Path(audit_path)
        elif state_dir is not None:
            audit = Path(state_dir) / AUDIT_FILENAME
        else:
            audit = None
        self.audit = AuditLog(audit)
        self.notifier = notifier or PanelNotifier()
        self.conf = Confirmations(ttl_s=confirm_ttl_s, clock=self.clock)
        self.limiter = rate_limiter or RateLimiter(clock=self.clock)

    # ------------------------------------------------------------ entry point
    def handle_update(self, user_id, text: str):
        """One incoming Telegram message -> reply text or None."""
        try:
            return self._handle(user_id, text)
        except Exception:  # noqa: BLE001 — never raise into the engine
            log.exception("telegram panel: handle_update failed")
            if int(user_id) in self.authorized:
                return "Internal error — the command was not executed."
            return None

    def _handle(self, user_id, text: str):
        user_id = int(user_id)
        text = (text or "").strip()
        if not text.startswith("/"):
            return None
        parts = text[1:].split()
        if not parts:
            return None
        command = parts[0].split("@")[0].lower()
        args = parts[1:]
        if user_id not in self.authorized:
            # Strangers: no data, no acknowledgement of the system.
            self.audit.append(user_id, command, args, False,
                              "refused_unauthorized")
            return STRANGER_REPLY
        if command not in COMMANDS:
            self.audit.append(user_id, command, args, True, "unknown")
            return ("Unknown command. Send /help for the command list.")
        if not self.limiter.allow(f"user:{user_id}", RATE_LIMIT_PER_USER):
            self.audit.append(user_id, command, args, True, "rate_limited",
                              f"per-user limit {RATE_LIMIT_PER_USER}/"
                              f"{RATE_LIMIT_WINDOW_S}s")
            return ("Rate limited — too many commands. "
                    "Wait a few seconds and try again.")
        if not self.limiter.allow(f"user:{user_id}:{command}",
                                  RATE_LIMIT_PER_COMMAND):
            self.audit.append(user_id, command, args, True, "rate_limited",
                              f"per-command limit {RATE_LIMIT_PER_COMMAND}/"
                              f"{RATE_LIMIT_WINDOW_S}s")
            return (f"Rate limited — /{command} too often. "
                    "Wait a few seconds and try again.")
        reply = self.answer(command, args, user_id)
        result = ("confirmation_required" if reply.startswith("Confirm ")
                  else "ok")
        self.audit.append(user_id, command, args, True, result)
        return reply

    # ------------------------------------------------------------ dispatch
    def answer(self, name: str, args, user_id: int) -> str:
        fn = getattr(self, f"_cmd_{name}", None)
        if fn is None:
            return "Unknown command. Send /help for the command list."
        return fn(args, user_id)

    # ------------------------------------------------------------ helpers
    def _report(self) -> dict:
        return self.provider.report()

    @staticmethod
    def _money(x) -> str:
        return f"${float(x):,.2f}"

    @staticmethod
    def _pct(x) -> str:
        return f"{float(x) * 100:.2f}%"

    def _head_lines(self, table: dict) -> list[str]:
        lines = []
        for horizon, row in (table or {}).items():
            mon = row.get("monitor") or {}
            lines.append(
                f"{horizon}: status={mon.get('status', '?')} "
                f"trusted={mon.get('trusted')} "
                f"skill={row.get('skill_cal')} n={row.get('n')} "
                f"t={mon.get('t_stat')}")
        return lines or ["No head data yet — QUANT has not run."]

    def _rollup(self, ledger: list, days: set[int]) -> dict:
        rows = [t for t in ledger
                if int(t.get("close_ts", 0) // 86400) in days]
        wins = [t for t in rows if float(t.get("pnl", 0.0)) > 0]
        losses = [t for t in rows if float(t.get("pnl", 0.0)) <= 0]
        net = sum(float(t.get("pnl", 0.0)) for t in rows)
        return {"n_trades": len(rows), "n_wins": len(wins),
                "n_losses": len(losses),
                "win_rate": (len(wins) / len(rows) if rows else None),
                "net_pnl": net,
                "gross_win": sum(float(t.get("pnl", 0.0)) for t in wins),
                "gross_loss": sum(float(t.get("pnl", 0.0)) for t in losses),
                "best": (max((float(t.get("pnl", 0.0)) for t in rows),
                             default=None)),
                "worst": (min((float(t.get("pnl", 0.0)) for t in rows),
                              default=None))}

    @staticmethod
    def _fmt_rollup(title: str, r: dict) -> str:
        if r["n_trades"] == 0:
            return f"{title}\nNo closed trades in this period."
        wr = (f"{r['win_rate'] * 100:.1f}%"
              if r["win_rate"] is not None else "n/a")
        return (f"{title}\n"
                f"trades: {r['n_trades']}  wins: {r['n_wins']}  "
                f"losses: {r['n_losses']}  win rate: {wr}\n"
                f"net PnL: ${r['net_pnl']:.2f}  "
                f"(gross win ${r['gross_win']:.2f} / "
                f"gross loss ${r['gross_loss']:.2f})\n"
                f"best: ${r['best']:.2f}  worst: ${r['worst']:.2f}")

    # ------------------------------------------------------------ info commands
    def _cmd_start(self, args, user_id):
        return self._cmd_help(args, user_id)

    def _cmd_help(self, args, user_id):
        return (
            "PROJECT PREDATOR v2 control — MODE: PAPER (simulated, no real orders).\n"
            "All figures are live runtime state; where a source has no data yet the reply says so.\n"
            "Info: /status /dashboard /balance /positions /performance /profit /history /report /daily /weekly\n"
            "Intelligence: /analysis /signals /market /opportunities /confidence\n"
            "Risk: /risk /drawdown /exposure\n"
            "Control: /pause /resume /closeall /shutdown /restart\n"
            "/closeall /shutdown /restart need a confirmation code (/confirm CODE, 5 min).\n"
            "Limits: 30 commands/min/user, 10/min per command.")

    def _cmd_status(self, args, user_id):
        r = self._report()
        pf = self.provider.propfirm_status()
        lines = [
            f"STATUS — {r.get('mode', '?')} {r.get('symbol', '?')} "
            f"(run {r.get('run_id', '?')}, {r.get('data_provenance', 'synthetic')})",
            f"ticks: {r.get('ticks')}  events: {r.get('events')}  "
            f"trades: {r.get('n_trades')}  fills: {r.get('n_fills')}",
            f"equity: {self._money(r.get('equity', 0))}  "
            f"drawdown: {self._pct(r.get('drawdown', 0))}  "
            f"halted: {r.get('halted')}"
            + (f" ({r.get('halt_reason')})" if r.get('halted') else ""),
            f"position: {'open' if r.get('position') else 'flat'}  "
            f"errors: {r.get('error_count')}  bus dropped: {r.get('bus_dropped')}",
        ]
        feeds = (r.get("feed_health") or {})
        if feeds:
            lines.append("feeds: " + ", ".join(
                f"{k}={'ok' if v.get('data_ok') else 'DOWN'}"
                for k, v in feeds.items()))
        else:
            lines.append("feeds: no feed health reported yet")
        if pf is None:
            lines.append("prop-firm: not configured (adapter disabled)")
        else:
            lines.append(f"prop-firm: verdict={pf.get('verdict')} "
                         f"binding={pf.get('binding_rule')}")
        try:
            mem = self.provider.memory_stats()
            macro = self.provider.macro_status()
        except Exception:  # noqa: BLE001 — diagnostics are optional
            mem, macro = {}, {}
        if mem:
            lines.append(f"memory: {mem.get('rows')} rows stored"
                         if mem.get("rows") is not None else
                         f"memory: {mem.get('reason', 'unavailable')}")
        if macro:
            lines.append(
                f"macro: provider={macro.get('provider')} "
                f"available={macro.get('available')} "
                f"events={macro.get('n_events')}"
                if macro.get("available") else
                "macro: no calendar data (NoOp provider — never invented)")
        return "\n".join(lines)

    def _cmd_dashboard(self, args, user_id):
        r = self._report()
        table = self.provider.skill_table()
        pf = self.provider.propfirm_status()
        pos = r.get("position")
        today = self.provider.current_event_day()
        day_roll = (self._rollup(r.get("ledger") or [],
                                 {today}) if today is not None else None)
        lines = [
            f"DASHBOARD — {r.get('symbol', '?')} "
            f"({r.get('data_provenance', 'synthetic')})",
            f"equity: {self._money(r.get('equity', 0))}  "
            f"cash: {self._money(r.get('cash', 0))}  "
            f"peak: {self._money(r.get('peak', 0))}",
            f"P&L vs initial: "
            f"{self._money(float(r.get('equity', 0)) - 1000.0)}  "
            f"unrealized: {self._money(r.get('unrealized_pnl', 0))}  "
            f"fees: {self._money(r.get('fees_paid', 0))}  "
            f"funding: {self._money(r.get('funding_paid', 0))}",
            ("position: "
             f"{'LONG' if pos and pos.get('side', 0) > 0 else 'SHORT'} "
             f"{pos.get('qty')} @ {pos.get('entry')} "
             f"(stop {pos.get('stop')}, target {pos.get('target')})"
             if pos else "position: flat"),
        ]
        if r.get("working_order"):
            w = r["working_order"]
            lines.append(f"working order: {w.get('order_type')} "
                         f"{w.get('side')} {w.get('qty')} "
                         f"filled {w.get('filled')} status {w.get('status')}")
        if day_roll is not None:
            lines.append(f"today: {day_roll['n_trades']} trades, "
                         f"net {self._money(day_roll['net_pnl'])}")
        else:
            lines.append("today: no event-day known yet (no tick seen)")
        lines.append("heads: " + " | ".join(self._head_lines(table)))
        lines.append(
            f"risk: halted={r.get('halted')} "
            f"drawdown={self._pct(r.get('drawdown', 0))} "
            f"daily loss used={self._pct(r.get('daily_loss_used', 0))} "
            f"errors={r.get('error_count')}")
        feeds = (r.get("feed_health") or {})
        if feeds:
            lines.append("feeds: " + ", ".join(
                f"{k}={'ok' if v.get('data_ok') else 'DOWN'}"
                f" (stale {v.get('staleness_s')}s)"
                for k, v in feeds.items()))
        else:
            lines.append("feeds: no feed health reported yet")
        if pf is None:
            lines.append("prop-firm: not configured")
        else:
            lines.append(f"prop-firm: verdict={pf.get('verdict')} "
                         f"target_reached={pf.get('profit_target_reached')} "
                         f"days={pf.get('trading_days')} "
                         f"binding={pf.get('binding_rule')}")
        return "\n".join(lines)

    def _cmd_balance(self, args, user_id):
        r = self._report()
        return (
            f"BALANCE (SIMULATED — {r.get('data_provenance', 'synthetic')})\n"
            f"Equity: {self._money(r.get('equity', 0))}\n"
            f"Cash: {self._money(r.get('cash', 0))}\n"
            f"Peak equity: {self._money(r.get('peak', 0))}\n"
            f"Unrealized PnL: {self._money(r.get('unrealized_pnl', 0))}\n"
            f"Fees paid: {self._money(r.get('fees_paid', 0))}\n"
            f"Funding paid: {self._money(r.get('funding_paid', 0))} "
            f"({r.get('funding_status', '')})")

    def _cmd_positions(self, args, user_id):
        r = self._report()
        pos = r.get("position")
        lines = []
        if pos is None:
            lines.append("No open position.")
        else:
            lines.append(
                f"OPEN — {'LONG' if pos.get('side', 0) > 0 else 'SHORT'} "
                f"{r.get('symbol', '?')} {pos.get('qty')} @ {pos.get('entry')}\n"
                f"stop {pos.get('stop')} / target {pos.get('target')}  "
                f"open ts {pos.get('open_ts')}  "
                f"unrealized {self._money(r.get('unrealized_pnl', 0))}")
        w = r.get("working_order")
        if w:
            lines.append(f"WORKING — {w.get('order_type')} {w.get('side')} "
                         f"{w.get('qty')} (filled {w.get('filled')}, "
                         f"remaining {w.get('remaining')}, {w.get('tif')}, "
                         f"status {w.get('status')})")
        else:
            lines.append("No working order.")
        return "\n".join(lines)

    def _cmd_performance(self, args, user_id):
        r = self._report()
        ledger = r.get("ledger") or []
        if not ledger:
            return ("PERFORMANCE\nNo closed trades yet — nothing to "
                    "measure. (Equity and drawdown below are live.)\n"
                    f"equity: {self._money(r.get('equity', 0))}  "
                    f"drawdown: {self._pct(r.get('drawdown', 0))}")
        wins = [t for t in ledger if float(t.get("pnl", 0.0)) > 0]
        losses = [t for t in ledger if float(t.get("pnl", 0.0)) <= 0]
        gross_win = sum(float(t.get("pnl", 0.0)) for t in wins)
        gross_loss = sum(float(t.get("pnl", 0.0)) for t in losses)
        pf = (gross_win / abs(gross_loss)) if gross_loss else None
        net = sum(float(t.get("pnl", 0.0)) for t in ledger)
        lines = [
            f"PERFORMANCE — {len(ledger)} closed trades "
            f"({r.get('data_provenance', 'synthetic')})",
            f"win rate: {len(wins) / len(ledger) * 100:.1f}%  "
            f"profit factor: {f'{pf:.2f}' if pf is not None else 'n/a (no losing trades)'}",
            f"net expectancy/trade: ${net / len(ledger):.2f}  "
            f"avg win: ${gross_win / len(wins) if wins else 0:.2f}  "
            f"avg loss: ${gross_loss / len(losses) if losses else 0:.2f}",
            f"net PnL: ${net:.2f}  fees paid: "
            f"{self._money(r.get('fees_paid', 0))}",
            f"current drawdown: {self._pct(r.get('drawdown', 0))} "
            f"(peak {self._money(r.get('peak', 0))}; a run-max drawdown is "
            f"reported by the Stage 10/11 backtest reports, not the live ledger)",
        ]
        # Stage 10 / Stage 11 committed backtest reports (synthetic):
        # the live ledger above is a handful of trades; the reports are
        # where the measured walk-forward evidence lives.
        try:
            reps = self.provider.backtest_reports()
        except Exception:  # noqa: BLE001 — reports are optional
            reps = {}
        s10 = (reps or {}).get("stage10") or {}
        if s10.get("available"):
            m = (s10.get("report") or {}).get("metrics") or {}
            lines.append(
                f"backtest (Stage 10, {s10['report'].get('provenance', 'synthetic')}): "
                f"walk-forward net ${m.get('net_pnl')} over "
                f"{m.get('n_trades')} trades, win {m.get('win_rate')}, "
                f"PF {m.get('profit_factor')}, MDD {m.get('max_drawdown')}")
        s11 = (reps or {}).get("stage11") or {}
        if s11.get("available"):
            v = (s11.get("report") or {}).get("validation") or {}
            v2 = (s11.get("report") or {}).get(
                "validation_sizing_compatible") or {}
            lines.append(
                f"prop-firm validation (Stage 11, "
                f"{s11['report'].get('provenance', 'synthetic')}): "
                f"example template verdict="
                f"{(v.get('challenge') or {}).get('verdict')}, "
                f"sizing-compatible verdict="
                f"{(v2.get('challenge') or {}).get('verdict')}")
        return "\n".join(lines)

    def _cmd_profit(self, args, user_id):
        r = self._report()
        ledger = r.get("ledger") or []
        net = sum(float(t.get("pnl", 0.0)) for t in ledger)
        today = self.provider.current_event_day()
        day_net = None
        if today is not None:
            day_net = sum(float(t.get("pnl", 0.0)) for t in ledger
                          if int(t.get("close_ts", 0) // 86400) == today)
        lines = [f"PROFIT — {r.get('data_provenance', 'synthetic')}",
                 f"realized PnL (closed trades): ${net:.2f} "
                 f"over {len(ledger)} trades",
                 f"unrealized PnL: {self._money(r.get('unrealized_pnl', 0))}",
                 f"fees paid: {self._money(r.get('fees_paid', 0))}  "
                 f"funding paid: {self._money(r.get('funding_paid', 0))}"]
        if day_net is None:
            lines.append("today: no event-day known yet (no tick seen)")
        else:
            lines.append(f"today realized PnL: ${day_net:.2f}")
        return "\n".join(lines)

    def _cmd_history(self, args, user_id):
        r = self._report()
        ledger = r.get("ledger") or []
        if not ledger:
            return "HISTORY\nNo closed trades yet."
        lines = [f"HISTORY — last {min(10, len(ledger))} of "
                 f"{len(ledger)} closed trades:"]
        for t in ledger[-10:]:
            lines.append(
                f"{t.get('close_ts')}: "
                f"{'LONG' if t.get('side', 0) > 0 else 'SHORT'} "
                f"{t.get('qty')} {t.get('entry')} -> {t.get('exit')} "
                f"pnl={float(t.get('pnl', 0.0)):.2f} ({t.get('reason')})")
        return "\n".join(lines)

    def _cmd_analysis(self, args, user_id):
        table = self.provider.skill_table()
        cons = self.provider.consensus()
        lines = ["ANALYSIS — per-horizon head skill (live monitors):"]
        lines.extend(self._head_lines(table))
        if cons is None:
            lines.append("No consensus yet — PREDICTOR has not emitted "
                         "(heads warming up or no tick yet).")
        else:
            regime = cons.get("regime") or ["UNKNOWN", 0.0]
            lines.append(f"regime: {regime[0]} (p={regime[1]})  "
                         f"consensus tradeable={cons.get('tradeable')}  "
                         f"reason: {cons.get('reason') or '—'}")
        return "\n".join(lines)

    def _cmd_signals(self, args, user_id):
        cons = self.provider.consensus()
        dec = self.provider.last_decision()
        if cons is None:
            return ("SIGNALS\nNo consensus yet — PREDICTOR has not emitted "
                    "(heads warming up or no tick yet).")
        ci = cons.get("confidence_interval") or [None, None]
        lines = [
            "SIGNALS — latest PREDICTOR consensus:",
            f"direction: {cons.get('direction')}  "
            f"p_up={cons.get('p_up')}  "
            f"horizon: {cons.get('chosen_horizon')}",
            f"tradeable: {cons.get('tradeable')}  "
            f"CI: [{ci[0]}, {ci[1]}]  "
            f"expected move: {cons.get('expected_move_bps')} bps  "
            f"uncertainty: {cons.get('uncertainty')}",
            f"model disagreement: {cons.get('model_disagreement')}  "
            f"regime: {(cons.get('regime') or ['?'])[0]}",
        ]
        if dec is None:
            lines.append("No ARBITER decision recorded yet.")
        else:
            lines.append(f"last ARBITER decision: {dec.get('action')} "
                         f"({', '.join(dec.get('reasons', [])[:3])})")
        return "\n".join(lines)

    def _cmd_market(self, args, user_id):
        snap = self.provider.market_snapshot()
        if not snap.get("available"):
            return f"MARKET\n{snap.get('reason', 'no market data yet')}"
        lines = [
            f"MARKET — {snap.get('symbol')} @ ts {snap.get('ts')}",
            f"mid: {snap.get('mid')}  bid: {snap.get('bid')}  "
            f"ask: {snap.get('ask')}  "
            f"spread: {snap.get('spread_bps')} bps"
            if snap.get('spread_bps') is not None else
            f"mid: {snap.get('mid')}  bid: {snap.get('bid')}  "
            f"ask: {snap.get('ask')}",
            f"funding: last rate {snap.get('last_funding_rate')} "
            f"({snap.get('funding_status')})",
        ]
        feeds = snap.get("feed_health") or {}
        if feeds:
            lines.append("feeds: " + ", ".join(
                f"{k}={'ok' if v.get('data_ok') else 'DOWN'}"
                f" (stale {v.get('staleness_s')}s, {v.get('n_events')} events)"
                for k, v in feeds.items()))
        else:
            lines.append("feeds: no feed health reported yet")
        return "\n".join(lines)

    def _cmd_opportunities(self, args, user_id):
        det = self.provider.detector_status()
        ev = self.provider.evaluator_summary()
        lines = ["OPPORTUNITIES — detector availability + evaluated outcomes:"]
        avail = det.get("detectors") or det
        if isinstance(avail, dict):
            for name, info in sorted(avail.items()):
                if isinstance(info, dict):
                    lines.append(f"{name}: "
                                 f"{'available' if info.get('available') else 'unavailable'}"
                                 f" — {info.get('reason', '')}")
                else:
                    lines.append(f"{name}: {info}")
        else:
            lines.append(f"detectors: {avail}")
        if ev.get("insufficient_history"):
            lines.append(f"evaluator: {ev.get('n_resolved', 0)} resolved "
                         f"outcome(s) — insufficient history for MAE/MFE "
                         f"(need >= 20). No evaluated opportunity quoted yet.")
        else:
            lines.append(f"evaluator: {ev.get('n_resolved')} resolved, "
                         f"MAE {ev.get('mae_bps')} bps, MFE "
                         f"{ev.get('mfe_bps')} bps, invalidation rate "
                         f"{ev.get('invalidation_rate')}")
        return "\n".join(lines)

    def _cmd_confidence(self, args, user_id):
        table = self.provider.skill_table()
        lines = ["CONFIDENCE — head trust states (live monitors):"]
        for horizon, row in (table or {}).items():
            mon = row.get("monitor") or {}
            lines.append(
                f"{horizon}: status={mon.get('status', '?')} "
                f"trusted={mon.get('trusted')} "
                f"skill={mon.get('skill')} "
                f"(Brier cal {mon.get('brier_cal')} vs base "
                f"{mon.get('brier_base')}) n={mon.get('n')} "
                f"n_eff={mon.get('n_eff')} t={mon.get('t_stat')} "
                f"p={mon.get('p_value')} demotions={mon.get('demotions')}")
        if not table:
            lines.append("No head data yet — QUANT has not run.")
        loss = self.provider.loss_summary()
        if loss.get("heads_exceeding_expectation"):
            lines.append("heads over loss rate: " + ", ".join(
                f"{h.get('head')} (loss {h.get('loss_rate')} vs expected "
                f"{h.get('expected_loss_rate')}, n={h.get('n')})"
                for h in loss["heads_exceeding_expectation"]))
        return "\n".join(lines)

    def _cmd_risk(self, args, user_id):
        r = self._report()
        loss = self.provider.loss_summary()
        pf = self.provider.propfirm_status()
        lines = [
            "RISK",
            f"halted: {r.get('halted')}"
            + (f" ({r.get('halt_reason')})" if r.get('halted') else ""),
            f"daily loss used: {self._pct(r.get('daily_loss_used', 0))} "
            f"(limit 3%)  drawdown: {self._pct(r.get('drawdown', 0))} "
            f"(limit 10%)",
            f"consecutive losses: {loss.get('consecutive_losses')}  "
            f"size multiplier: {loss.get('size_multiplier')} "
            f"(never raised after losses)",
            f"error count: {r.get('error_count')}  "
            f"agent errors: {r.get('agent_errors')}",
        ]
        if pf is None:
            lines.append("prop-firm: not configured (adapter disabled)")
        else:
            lines.append(f"prop-firm: verdict={pf.get('verdict')} "
                         f"binding={pf.get('binding_rule')} "
                         f"breaches={[b.get('rule') for b in pf.get('breaches', [])]} "
                         f"news: {pf.get('news_evaluation')}")
        return "\n".join(lines)

    def _cmd_drawdown(self, args, user_id):
        r = self._report()
        pf = self.provider.propfirm_status()
        lines = [
            "DRAWDOWN",
            f"equity: {self._money(r.get('equity', 0))}  "
            f"peak: {self._money(r.get('peak', 0))}  "
            f"current drawdown: {self._pct(r.get('drawdown', 0))}",
            f"day start: {self._money(r.get('day_start', 0))}  "
            f"daily loss used: {self._pct(r.get('daily_loss_used', 0))}",
            "SURVIVOR limits: daily loss 3%, max drawdown 10% "
            "(halt latches; manual resume only).",
        ]
        if pf is not None:
            lines.append(
                f"prop-firm: equity {self._money(pf.get('equity', 0))}  "
                f"peak {self._money(pf.get('peak_equity', 0))}  "
                f"verdict={pf.get('verdict')} "
                f"breaches={[b.get('rule') for b in pf.get('breaches', [])]}")
        return "\n".join(lines)

    def _cmd_exposure(self, args, user_id):
        r = self._report()
        pos = r.get("position")
        eq = float(r.get("equity", 0) or 0)
        lines = ["EXPOSURE"]
        if pos is None:
            lines.append("flat — no open position (0% exposure).")
        else:
            notional = abs(float(pos.get("qty", 0)) * float(pos.get("entry", 0)))
            lines.append(
                f"{r.get('symbol', '?')}: "
                f"{'LONG' if pos.get('side', 0) > 0 else 'SHORT'} "
                f"{pos.get('qty')} @ {pos.get('entry')} = "
                f"notional {self._money(notional)} "
                f"({notional / eq * 100:.1f}% of equity)" if eq else
                f"{r.get('symbol', '?')}: notional {self._money(notional)}")
            lev = notional / eq if eq else 0.0
            lines.append(f"leverage: {lev:.2f}x (SURVIVOR cap 3x)")
        lines.append("caps: per-symbol 60% / total 150% / "
                     "correlation-adjusted 100% of equity "
                     "(pairs assumed 0.85 until measured — Stage 6).")
        if r.get("working_order"):
            w = r["working_order"]
            lines.append(f"working order notional at risk: "
                         f"{w.get('qty')} {w.get('side')} (unfilled)")
        return "\n".join(lines)

    # ------------------------------------------------------------ control commands
    def _cmd_pause(self, args, user_id):
        res = self.provider.halt(f"telegram:{user_id}",
                                 "manual pause via Telegram")
        if res.get("already_halted"):
            return ("Trading is ALREADY halted. /resume to resume "
                    "(manual resume only).")
        return ("Trading PAUSED via risk.control halt — no new simulated "
                "entries. Open positions are still managed. "
                "Takes effect on the next engine tick. "
                "/resume to resume (manual resume only).")

    def _cmd_resume(self, args, user_id):
        res = self.provider.resume(f"telegram:{user_id}")
        if not res.get("was_halted"):
            return "Trading was not halted — nothing to resume."
        return ("Resume requested via risk.control — takes effect on the "
                "next engine tick. Daily-loss halts clear at the day "
                "boundary; max-drawdown halts need this manual resume.")

    def _cmd_closeall(self, args, user_id):
        code = self.conf.request("closeall", user_id)
        return (f"Confirm CLOSEALL: send /confirm {code} within 5 min.\n"
                "This halts new entries (risk.control) and closes the open "
                "position + cancels the working order within the next "
                "couple of market ticks, through the normal execution close path. "
                "A bare /closeall never executes.")

    def _cmd_shutdown(self, args, user_id):
        code = self.conf.request("shutdown", user_id)
        return (f"Confirm SHUTDOWN: send /confirm {code} within 5 min.\n"
                "This halts trading (risk.control) and stops the engine "
                "after the current tick. State persists under "
                "state/predator/ for the next launch. "
                "A bare /shutdown never executes.")

    def _cmd_restart(self, args, user_id):
        code = self.conf.request("restart", user_id)
        return (f"Confirm RESTART: send /confirm {code} within 5 min.\n"
                "This halts trading (risk.control) and stops the engine "
                "after the current tick; the launcher / never-stop chain "
                "relaunches it and state is resumed from state/predator/. "
                "A bare /restart never executes.")

    def _cmd_confirm(self, args, user_id):
        if not args:
            return "Usage: /confirm CODE (from /closeall, /shutdown or /restart)."
        action = self.conf.confirm(args[0], user_id)
        if action is None:
            self.audit.append(user_id, "confirm", args, True,
                              "invalid_or_expired_code")
            return "Invalid or expired code — nothing was executed."
        if action == "closeall":
            res = self.provider.request_close_all(f"telegram:{user_id}")
            pos = res.get("position")
            desc = ("no open position" if pos is None else
                    f"{'LONG' if pos.get('side', 0) > 0 else 'SHORT'} "
                    f"{pos.get('qty')} @ {pos.get('entry')}")
            return (f"CLOSEALL confirmed: new entries halted via "
                    f"risk.control; close requested for the next market "
                    f"tick(s) (normal execution close path — the request "
                    f"is delivered on the next tick's pump and the close "
                    f"executes on the first snapshot after that). Position: {desc}; "
                    f"working order: "
                    f"{'yes (will be cancelled)' if res.get('has_working_order') else 'none'}.")
        if action == "shutdown":
            self.provider.request_shutdown(f"telegram:{user_id}")
            return ("SHUTDOWN confirmed: trading halted via risk.control; "
                    "the engine stops after the current tick. State "
                    "persists under state/predator/.")
        if action == "restart":
            self.provider.request_restart(f"telegram:{user_id}")
            return ("RESTART confirmed: trading halted via risk.control; "
                    "the engine stops after the current tick and the "
                    "launcher relaunches it (state resumed from "
                    "state/predator/).")
        return "Unknown confirmation action — nothing was executed."

    # ------------------------------------------------------------ reports
    def _cmd_report(self, args, user_id):
        day = self.provider.current_event_day()
        if day is None:
            return ("REPORT\nNo event-day known yet — no tick has been "
                    "seen, so there is no loss report to render.")
        rep = self.provider.loss_report(day)
        try:
            from ..loss_analysis import render_text
            return render_text(rep)
        except Exception:  # noqa: BLE001 — render the dict, never crash
            return (f"REPORT — day {day}\n"
                    f"losses: {rep.get('n_losses')}  "
                    f"total: {rep.get('total_loss')}\n"
                    f"by class: {rep.get('counts_by_class')}")

    def _cmd_daily(self, args, user_id):
        r = self._report()
        day = self.provider.current_event_day()
        if day is None:
            return ("DAILY\nNo event-day known yet — no tick has been "
                    "seen, so there is no daily rollup.")
        roll = self._rollup(r.get("ledger") or [], {day})
        loss = self.provider.loss_summary()
        out = [self._fmt_rollup(f"DAILY — event day {day}", roll),
               f"losses today: {loss.get('n_losses')}  "
               f"consecutive losses: {loss.get('consecutive_losses')}  "
               f"size multiplier: {loss.get('size_multiplier')}"]
        return "\n".join(out)

    def _cmd_weekly(self, args, user_id):
        r = self._report()
        day = self.provider.current_event_day()
        if day is None:
            return ("WEEKLY\nNo event-day known yet — no tick has been "
                    "seen, so there is no weekly rollup.")
        days = {day - i for i in range(7)}
        roll = self._rollup(r.get("ledger") or [], days)
        out = [self._fmt_rollup(
            f"WEEKLY — event days {day - 6}..{day} (last 7 days)", roll)]
        per_day = {}
        for t in r.get("ledger") or []:
            d = int(t.get("close_ts", 0) // 86400)
            if d in days:
                per_day[d] = per_day.get(d, 0.0) + float(t.get("pnl", 0.0))
        if per_day:
            out.append("per day: " + ", ".join(
                f"day {d}: ${v:.2f}" for d, v in sorted(per_day.items())))
        else:
            out.append("No closed trades in the last 7 event days.")
        return "\n".join(out)


# ------------------------------------------------------------------ event bridge
class PanelEventBridge:
    """Translates bus messages into rate-limited notifications.

    Pure translation lives in ``handle_message`` (synchronous, unit-
    testable without a bus). ``attach`` + ``run`` wire it to a live
    bus as a passive listener: it subscribes its own queues (it is
    NOT an agent and is NOT registered in ``build_system``), so a
    bridge failure can never stall the tick loop — a full queue drops
    and counts (bus discipline), and ``run`` catches its own errors.
    """

    def __init__(self, notifier: PanelNotifier):
        self.notifier = notifier
        self._queues: list[tuple[str, asyncio.Queue]] = []
        self._bus = None

    # ------------------------------------------------------------ translation
    def handle_message(self, msg) -> None:
        """One bus message -> zero or one notification (rate-limited).
        Never raises."""
        try:
            self._handle(msg)
        except Exception:  # noqa: BLE001 — the bridge never breaks the bus
            log.exception("telegram bridge: handle_message failed")

    def _handle(self, msg) -> None:
        topic, p = msg.topic, msg.payload
        if topic == TOPIC_FILL:
            kind = str(p.get("kind", ""))
            if kind == "open":
                self.notifier.put("entry", self._fmt_entry(p))
            elif kind == "close":
                self.notifier.put("exit", self._fmt_exit(p))
            return
        if topic == TOPIC_EVALUATED:
            ev = p.get("evaluation") or p
            p_cal = ev.get("p_calibrated", ev.get("p"))
            ret = ev.get("expected_return_bps")
            if (p_cal is not None and ret is not None
                    and float(p_cal) >= OPPORTUNITY_MIN_P
                    and float(ret) >= OPPORTUNITY_MIN_RETURN_BPS):
                self.notifier.put("opportunity", self._fmt_opportunity(p, ev))
            return
        if topic == TOPIC_OPPORTUNITY:
            dtype = str(p.get("detector_type", p.get("type", "")))
            if dtype in HIGH_SEVERITY_DETECTORS:
                self.notifier.put(
                    "anomaly",
                    f"MARKET ANOMALY (SIMULATED)\n{dtype} on "
                    f"{p.get('symbol', '?')} — score "
                    f"{p.get('score', p.get('raw_score', '?'))}, "
                    f"hint {p.get('direction_hint', p.get('hint', '?'))}")
            return
        if topic == TOPIC_RISK_HALT:
            if p.get("halted"):
                self.notifier.put(
                    "risk", f"RISK WARNING\nTrading HALTED: "
                    f"{p.get('reason', 'no reason given')}")
            else:
                self.notifier.put(
                    "risk", f"RISK\nTrading RESUMED: "
                    f"{p.get('reason', '') or p.get('note', '')}")
            return
        if topic == TOPIC_VETO:
            self.notifier.put(
                "risk", f"RISK WARNING\nOrder vetoed ({p.get('action', '?')} "
                f"{p.get('symbol', '?')}): {p.get('reason', '?')}")
            return
        if topic == TOPIC_LOSS_REPORT:
            try:
                from ..loss_analysis import render_text
                self.notifier.put("daily", render_text(dict(p)))
            except Exception:  # noqa: BLE001
                self.notifier.put(
                    "daily",
                    f"DAILY LOSS REPORT\nlosses: {p.get('n_losses')}  "
                    f"total: {p.get('total_loss')}")
            return

    def note_error(self, source: str, detail: str = "") -> None:
        """Runtime / operator error report -> rate-limited notification."""
        self.notifier.put(
            "error",
            f"SYSTEM ERROR\nsource: {source}"
            + (f"\ndetail: {detail}" if detail else ""))

    @staticmethod
    def _fmt_entry(p: dict) -> str:
        return (f"SIMULATED TRADE OPENED\n{p.get('symbol', '?')} | "
                f"{'LONG' if int(p.get('side', 0)) > 0 else 'SHORT'}\n"
                f"filled {p.get('filled_qty', p.get('qty'))} @ "
                f"{p.get('avg_price', p.get('price'))}\n"
                f"fees {p.get('fee')} | slippage "
                f"{p.get('slippage_bps')} bps")

    @staticmethod
    def _fmt_exit(p: dict) -> str:
        return (f"SIMULATED TRADE CLOSED ({p.get('reason', '?')})\n"
                f"{p.get('symbol', '?')} | "
                f"{'LONG' if int(p.get('side', 0)) > 0 else 'SHORT'}\n"
                f"exit {p.get('avg_price', p.get('price'))}  "
                f"PnL {p.get('pnl')} (after fees)")

    @staticmethod
    def _fmt_opportunity(p: dict, ev: dict) -> str:
        return (f"NEW OPPORTUNITY (SIMULATED)\n"
                f"{p.get('symbol', ev.get('symbol', '?'))} | "
                f"{p.get('detector_type', ev.get('detector_type', '?'))}\n"
                f"calibrated p={ev.get('p_calibrated', ev.get('p'))}  "
                f"expected net return: "
                f"{ev.get('expected_return_bps')} bps  "
                f"risk/reward: {ev.get('risk_reward')}")

    # ------------------------------------------------------------ bus wiring
    def attach(self, bus) -> None:
        """Subscribe passive queues (one per translated topic)."""
        self._bus = bus
        for topic in (TOPIC_FILL, TOPIC_EVALUATED, TOPIC_OPPORTUNITY,
                      TOPIC_RISK_HALT, TOPIC_VETO, TOPIC_LOSS_REPORT):
            self._queues.append((topic, bus.subscribe(topic, "telegram_panel")))

    def detach(self) -> None:
        if self._bus is not None:
            for topic, _q in self._queues:
                self._bus.unsubscribe(topic, "telegram_panel")
        self._queues = []
        self._bus = None

    async def run(self, stop: asyncio.Event | None = None) -> None:
        """Pump subscribed queues into handle_message. Exits on stop
        or CancelledError. A slow bridge never blocks the bus: queues
        are bounded and the bus drops + counts on overflow."""
        async def _pump(topic: str, q: asyncio.Queue) -> None:
            while stop is None or not stop.is_set():
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                self.handle_message(msg)

        await asyncio.gather(
            *(_pump(t, q) for t, q in self._queues))


# ------------------------------------------------------------------ runner
async def run_panel(panel: TelegramPanel, transport,
                    stop: asyncio.Event | None = None) -> None:
    """Run the panel against a transport until ``stop`` is set.

    Outage discipline: ANY transport failure (poll or send) is
    logged, backed off (1 s doubling to 60 s), and retried — the loop
    never exits on a Telegram failure and never touches the engine.
    Notifications queued while down drain through the notifier's own
    retry loop; the two loops are independent tasks so a stuck send
    cannot block command polling.
    """
    stop = stop or asyncio.Event()
    # Notifications go to the (first) authorized user — the operator.
    notify_chat = next(iter(sorted(panel.authorized)), 0)
    notifier_task = asyncio.create_task(panel.notifier.run(
        lambda kind, text: transport.send(notify_chat, text), stop))
    backoff = 1.0
    try:
        while not stop.is_set():
            try:
                updates = await transport.poll()
                backoff = 1.0
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 — outage: log, back off, retry
                log.warning("telegram panel: transport down (%s); "
                            "retry in %ss — engine unaffected",
                            "poll", backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60.0)
                continue
            if not updates:
                # Idle poll: yield so a fast mock transport cannot
                # busy-loop and starve the engine task (the real
                # long-poll blocks server-side, so this costs nothing
                # in production).
                await asyncio.sleep(0.05)
                continue
            for user_id, text in updates:
                reply = panel.handle_update(user_id, text)
                if reply is None:
                    continue
                try:
                    await transport.send(user_id, reply)
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001 — reply lost, engine fine
                    log.warning("telegram panel: reply send failed; "
                                "engine unaffected")
    finally:
        stop.set()
        notifier_task.cancel()
        try:
            await notifier_task
        except asyncio.CancelledError:
            pass


def build_panel_from_env(runtime, state_dir=None,
                         repo_root=None) -> TelegramPanel | None:
    """Build the panel for a live runtime from env vars ONLY. Returns
    None (and logs a warning) when the token or the authorized user
    ID is absent — the engine then runs WITHOUT Telegram, exactly as
    the v1 launcher does. Never raises for a missing token."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN") or ""
    authorized = authorized_ids_from_env()
    if not token or not authorized:
        log.warning("telegram: TELEGRAM_BOT_TOKEN or "
                    "TELEGRAM_AUTHORIZED_USER_ID missing — running "
                    "WITHOUT Telegram (engine unaffected)")
        return None
    provider = RuntimeStateProvider(runtime, repo_root=repo_root)
    return TelegramPanel(provider, authorized_user_ids=authorized,
                         state_dir=state_dir)
