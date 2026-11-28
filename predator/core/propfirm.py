"""Stage 11 — Prop-firm compatibility adapter (Part 13). Pure module,
stdlib only, no I/O, no network, no wall clock (all times are event
times passed in by the caller).

WIRING (the decision recorded here): the adapter sits AFTER SURVIVOR
in the approval chain — ARBITER decides, SURVIVOR approves (or vetoes)
with ``Survivor.check_order``, and only then does
``PropFirmAdapter.check_order`` run. The single entry point is
``check_order(survivor_result, ...)``: an order is approved only when
BOTH approve. SURVIVOR's veto is ABSOLUTE — the adapter can never
approve what SURVIVOR vetoed, and it can never weaken a SURVIVOR
decision (it only adds further vetoes). The adapter never sizes, never
places an order, never closes a position: it gates NEW positions only.
Closing a position (e.g. flat-before-weekend) is the operator's /
runtime's job; the adapter REPORTS what should be flat, it does not
act on it.

RULES (each independently enableable; every rule is a parameter, never
a hardcoded firm's rule — see ``predator/config/propfirm_example.yaml``,
whose values are EXAMPLES, not any real firm's rules):

1. daily_drawdown — equity may not fall more than ``limit`` below the
   day-start equity (STATIC) or below the intraday peak (TRAILING,
   default). The day is the event-time day (``int(ts // 86400)``, the
   same day definition SURVIVOR uses). A breach LATCHES: the adapter
   blocks new positions until a manual reset (``manual_reset``), the
   same manual-only un-halt discipline as SURVIVOR's max drawdown.
2. overall_drawdown — equity may not fall more than ``limit`` below
   the initial capital (STATIC) or below the all-time peak equity
   (TRAILING, default). Also latching.
3. profit_target — the challenge pass threshold: equity >=
   initial * (1 + target). Reaching it does not auto-stop anything;
   it is reported in ``challenge_status`` (the operator decides what
   "pass" means for the firm in question).
4. max_leverage — notional / equity of the new order may not exceed
   ``max_leverage``. This is INDEPENDENT of SURVIVOR's leverage cap:
   the stricter of the two binds, and the adapter never raises
   SURVIVOR's cap.
5. position_limits — per-symbol notional cap, total notional cap,
   and max open positions (counted from fills the adapter has seen).
6. min_trading_days — the challenge requires at least ``min_days``
   distinct event-time days with at least one trade opened. Counted,
   never assumed: a run spanning one day cannot meet a 5-day minimum.
7. news — no NEW positions within ``window_s`` before/after a
   high-impact macro event (consumes the MACRO agent's provider:
   ``NoOpMacroProvider`` or ``FileMacroProvider``). With the NoOp
   provider (``available == False``) the rule is INERT and reports
   ``news_status: "no_calendar_data"`` — it never invents events and
   never blocks on the absence of data, but a challenge verdict then
   marks news as UNEVALUATED, never as passed.
8. weekend — no NEW positions from Friday ``friday_close`` (UTC)
   through Monday ``monday_open`` (UTC); an optional
   ``flat_before_weekend`` flag reports open positions that should be
   closed before the cutoff (the adapter does not close them).
9. consistency — no single event-time day may contribute more than
   ``max_day_share`` of the total profit (sum of day PnLs, only when
   the total is positive; a non-positive total makes the rule
   not-applicable, and the challenge cannot pass on profit anyway).

TRAILING MATH (exact, tested): ``peak`` is the highest equity ever
seen by ``update_equity``; ``day_peak`` the highest equity seen on
the current event-time day; ``day_start`` the equity at the first
update of the day. Trailing drawdown = (peak - equity) / peak;
static daily = (day_start - equity) / day_start; static overall =
(initial - equity) / initial. All fractions of the reference equity,
never of the current equity (dividing by the falling equity would
shrink the measured drawdown as the account falls).

FIRM RULES — HONESTY NOTE: no real firm's rules are hardcoded or
claimed anywhere in this module. The example template is labelled
EXAMPLE. No firm is named as permitting automated trading: the
operator MUST check the firm's current official documentation before
using any rule set, because firms change rules and many forbid
automated / copy trading outright. If a future operator loads a
firm's published rules, the config file must carry a
``source`` + ``source_date`` field (``PropFirmRules.from_dict``
accepts and preserves them) so the provenance is auditable.

All market-data results are SYNTHETIC unless a ``data_provenance``
of "recorded" / "live" is passed in — no real recorded data exists
yet (Stage 8).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

# ------------------------------------------------------------ defaults (EXAMPLES)
# These defaults mirror predator/config/propfirm_example.yaml. They are
# EXAMPLE values for a hypothetical challenge, NOT any real firm's
# rules. Change them only by loading a config file (see load_rules).
DEFAULT_DAILY_DD_LIMIT = 0.05
DEFAULT_OVERALL_DD_LIMIT = 0.10
DEFAULT_PROFIT_TARGET = 0.08
DEFAULT_MAX_LEVERAGE = 3.0
DEFAULT_MAX_SYMBOL_NOTIONAL = 1.00   # fraction of equity
DEFAULT_MAX_TOTAL_NOTIONAL = 1.50    # fraction of equity
DEFAULT_MAX_OPEN_POSITIONS = 3
DEFAULT_MIN_TRADING_DAYS = 5
DEFAULT_MAX_DAY_SHARE = 0.30
DEFAULT_NEWS_WINDOW_S = 1800.0      # 30 minutes either side
DEFAULT_FRIDAY_CLOSE_HOUR = 21      # UTC hour, Friday
DEFAULT_MONDAY_OPEN_HOUR = 1        # UTC hour, Monday

RULE_KEYS = (
    "daily_drawdown", "overall_drawdown", "profit_target",
    "max_leverage", "position_limits", "min_trading_days",
    "news", "weekend", "consistency",
)


def event_day(ts: float) -> int:
    """Event-time day (same definition SURVIVOR / Stage 9 use)."""
    return int(float(ts) // 86400)


def _utc_parts(ts: float) -> tuple[int, int, int]:
    """(weekday Mon=0..Sun=6, hour, minute) of an event-time ts, in UTC."""
    dt = datetime.fromtimestamp(float(ts), tz=timezone.utc)
    return dt.weekday(), dt.hour, dt.minute


# ------------------------------------------------------------ config
@dataclass
class PropFirmRules:
    """One rule set. Every rule has an ``*_enabled`` switch; disabled
    rules are inert (they neither block nor report a breach).

    ``source`` / ``source_date`` are provenance ONLY (e.g. "firm X
    official rules page, as published on 2026-11-28 — verify before
    use"); they change no behaviour. ``source`` is empty for the
    example template.
    """
    enabled: bool = True
    # daily drawdown
    daily_dd_enabled: bool = True
    daily_dd_limit: float = DEFAULT_DAILY_DD_LIMIT
    daily_dd_trailing: bool = True
    # overall drawdown
    overall_dd_enabled: bool = True
    overall_dd_limit: float = DEFAULT_OVERALL_DD_LIMIT
    overall_dd_trailing: bool = True
    # profit target
    profit_target_enabled: bool = True
    profit_target: float = DEFAULT_PROFIT_TARGET
    # leverage
    max_leverage_enabled: bool = True
    max_leverage: float = DEFAULT_MAX_LEVERAGE
    # position limits
    position_limits_enabled: bool = True
    max_symbol_notional: float = DEFAULT_MAX_SYMBOL_NOTIONAL
    max_total_notional: float = DEFAULT_MAX_TOTAL_NOTIONAL
    max_open_positions: int = DEFAULT_MAX_OPEN_POSITIONS
    # minimum trading days
    min_days_enabled: bool = True
    min_trading_days: int = DEFAULT_MIN_TRADING_DAYS
    # news
    news_enabled: bool = True
    news_window_s: float = DEFAULT_NEWS_WINDOW_S
    news_impacts: tuple = ("high",)
    # weekend
    weekend_enabled: bool = True
    friday_close_hour: int = DEFAULT_FRIDAY_CLOSE_HOUR
    monday_open_hour: int = DEFAULT_MONDAY_OPEN_HOUR
    flat_before_weekend: bool = False
    # consistency
    consistency_enabled: bool = True
    max_day_share: float = DEFAULT_MAX_DAY_SHARE
    # provenance (no behavioural effect)
    source: str = ""
    source_date: str = ""

    def __post_init__(self):
        for name in ("daily_dd_limit", "overall_dd_limit", "profit_target",
                     "max_day_share"):
            v = getattr(self, name)
            if not 0.0 < float(v) <= 1.0:
                raise ValueError(f"PropFirmRules.{name} must be in (0, 1], got {v!r}")
        for name in ("max_symbol_notional", "max_total_notional"):
            # Notional fractions of equity: may exceed 1 (leverage).
            if float(getattr(self, name)) <= 0:
                raise ValueError(f"PropFirmRules.{name} must be > 0")
        if self.max_leverage <= 0:
            raise ValueError("PropFirmRules.max_leverage must be > 0")
        if self.max_open_positions < 1:
            raise ValueError("PropFirmRules.max_open_positions must be >= 1")
        if self.min_trading_days < 1:
            raise ValueError("PropFirmRules.min_trading_days must be >= 1")
        if self.news_window_s < 0:
            raise ValueError("PropFirmRules.news_window_s must be >= 0")
        if not 0 <= self.friday_close_hour <= 23:
            raise ValueError("friday_close_hour must be 0..23")
        if not 0 <= self.monday_open_hour <= 23:
            raise ValueError("monday_open_hour must be 0..23")

    # -------------------------------------------------------- (de)serialise
    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "daily_drawdown": {"enabled": self.daily_dd_enabled,
                               "limit": self.daily_dd_limit,
                               "trailing": self.daily_dd_trailing},
            "overall_drawdown": {"enabled": self.overall_dd_enabled,
                                 "limit": self.overall_dd_limit,
                                 "trailing": self.overall_dd_trailing},
            "profit_target": {"enabled": self.profit_target_enabled,
                              "target": self.profit_target},
            "max_leverage": {"enabled": self.max_leverage_enabled,
                             "max": self.max_leverage},
            "position_limits": {"enabled": self.position_limits_enabled,
                                "max_symbol_notional": self.max_symbol_notional,
                                "max_total_notional": self.max_total_notional,
                                "max_open_positions": self.max_open_positions},
            "min_trading_days": {"enabled": self.min_days_enabled,
                                 "min_days": self.min_trading_days},
            "news": {"enabled": self.news_enabled,
                     "window_s": self.news_window_s,
                     "impacts": list(self.news_impacts)},
            "weekend": {"enabled": self.weekend_enabled,
                        "friday_close_hour": self.friday_close_hour,
                        "monday_open_hour": self.monday_open_hour,
                        "flat_before_weekend": self.flat_before_weekend},
            "consistency": {"enabled": self.consistency_enabled,
                            "max_day_share": self.max_day_share},
            "source": self.source, "source_date": self.source_date,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PropFirmRules":
        """Build from a nested dict (the shape ``to_dict`` produces).
        An UNKNOWN top-level or per-rule key raises ValueError — a
        typo'd rule name must never silently become a missing rule."""
        if not isinstance(d, dict):
            raise ValueError("prop-firm rules must be a dict")
        unknown = sorted(set(d) - set(RULE_KEYS) - {"enabled", "source", "source_date"})
        if unknown:
            raise ValueError(f"unknown prop-firm rule key(s): {unknown} "
                             f"(known: {sorted(RULE_KEYS)})")

        def section(name):
            sec = d.get(name, {}) or {}
            if not isinstance(sec, dict):
                raise ValueError(f"rule {name!r} must be a dict")
            return sec

        allowed = {
            "daily_drawdown": {"enabled", "limit", "trailing"},
            "overall_drawdown": {"enabled", "limit", "trailing"},
            "profit_target": {"enabled", "target"},
            "max_leverage": {"enabled", "max"},
            "position_limits": {"enabled", "max_symbol_notional",
                                "max_total_notional", "max_open_positions"},
            "min_trading_days": {"enabled", "min_days"},
            "news": {"enabled", "window_s", "impacts"},
            "weekend": {"enabled", "friday_close_hour", "monday_open_hour",
                        "flat_before_weekend"},
            "consistency": {"enabled", "max_day_share"},
        }
        for name, keys in allowed.items():
            extra = sorted(set(section(name)) - keys)
            if extra:
                raise ValueError(f"unknown key(s) in rule {name!r}: {extra}")
        dd, od = section("daily_drawdown"), section("overall_drawdown")
        pt, lev = section("profit_target"), section("max_leverage")
        pl, md = section("position_limits"), section("min_trading_days")
        nw, we = section("news"), section("weekend")
        cs = section("consistency")
        return cls(
            enabled=bool(d.get("enabled", True)),
            daily_dd_enabled=bool(dd.get("enabled", True)),
            daily_dd_limit=float(dd.get("limit", DEFAULT_DAILY_DD_LIMIT)),
            daily_dd_trailing=bool(dd.get("trailing", True)),
            overall_dd_enabled=bool(od.get("enabled", True)),
            overall_dd_limit=float(od.get("limit", DEFAULT_OVERALL_DD_LIMIT)),
            overall_dd_trailing=bool(od.get("trailing", True)),
            profit_target_enabled=bool(pt.get("enabled", True)),
            profit_target=float(pt.get("target", DEFAULT_PROFIT_TARGET)),
            max_leverage_enabled=bool(lev.get("enabled", True)),
            max_leverage=float(lev.get("max", DEFAULT_MAX_LEVERAGE)),
            position_limits_enabled=bool(pl.get("enabled", True)),
            max_symbol_notional=float(pl.get("max_symbol_notional", DEFAULT_MAX_SYMBOL_NOTIONAL)),
            max_total_notional=float(pl.get("max_total_notional", DEFAULT_MAX_TOTAL_NOTIONAL)),
            max_open_positions=int(pl.get("max_open_positions", DEFAULT_MAX_OPEN_POSITIONS)),
            min_days_enabled=bool(md.get("enabled", True)),
            min_trading_days=int(md.get("min_days", DEFAULT_MIN_TRADING_DAYS)),
            news_enabled=bool(nw.get("enabled", True)),
            news_window_s=float(nw.get("window_s", DEFAULT_NEWS_WINDOW_S)),
            news_impacts=tuple(nw.get("impacts", ["high"])),
            weekend_enabled=bool(we.get("enabled", True)),
            friday_close_hour=int(we.get("friday_close_hour", DEFAULT_FRIDAY_CLOSE_HOUR)),
            monday_open_hour=int(we.get("monday_open_hour", DEFAULT_MONDAY_OPEN_HOUR)),
            flat_before_weekend=bool(we.get("flat_before_weekend", False)),
            consistency_enabled=bool(cs.get("enabled", True)),
            max_day_share=float(cs.get("max_day_share", DEFAULT_MAX_DAY_SHARE)),
            source=str(d.get("source", "") or ""),
            source_date=str(d.get("source_date", "") or ""),
        )

    @classmethod
    def from_yaml_text(cls, text: str) -> "PropFirmRules":
        return cls.from_dict(_parse_yaml_subset(text))

    @classmethod
    def from_env(cls, prefix: str = "PROPFIRM_",
                 env: dict | None = None) -> "PropFirmRules":
        """Build from environment variables (never a secret — these are
        risk parameters, not credentials). Recognised vars:
        ``<prefix>ENABLED``, ``<prefix>DAILY_DD``, ``<prefix>OVERALL_DD``,
        ``<prefix>PROFIT_TARGET``, ``<prefix>MAX_LEVERAGE``,
        ``<prefix>MIN_TRADING_DAYS``, ``<prefix>MAX_DAY_SHARE``,
        ``<prefix>NEWS_WINDOW_S``. Unset vars keep the defaults."""
        src = os.environ if env is None else env

        def fget(name, default):
            raw = src.get(prefix + name)
            return float(raw) if raw is not None else default

        def iget(name, default):
            raw = src.get(prefix + name)
            return int(raw) if raw is not None else default

        def bget(name, default):
            raw = src.get(prefix + name)
            if raw is None:
                return default
            return str(raw).strip().lower() in ("1", "true", "yes", "on")
        return cls(
            enabled=bget("ENABLED", True),
            daily_dd_limit=fget("DAILY_DD", DEFAULT_DAILY_DD_LIMIT),
            overall_dd_limit=fget("OVERALL_DD", DEFAULT_OVERALL_DD_LIMIT),
            profit_target=fget("PROFIT_TARGET", DEFAULT_PROFIT_TARGET),
            max_leverage=fget("MAX_LEVERAGE", DEFAULT_MAX_LEVERAGE),
            min_trading_days=iget("MIN_TRADING_DAYS", DEFAULT_MIN_TRADING_DAYS),
            max_day_share=fget("MAX_DAY_SHARE", DEFAULT_MAX_DAY_SHARE),
            news_window_s=fget("NEWS_WINDOW_S", DEFAULT_NEWS_WINDOW_S),
        )


def example_rules() -> PropFirmRules:
    """The example template's values as a rules object (EXAMPLES only)."""
    return PropFirmRules()


# ------------------------------------------------------------ minimal YAML subset
def _yaml_scalar(raw: str):
    raw = raw.strip()
    if raw == "" or raw in ("~", "null", "Null", "NULL"):
        return None
    if raw in ("true", "True", "TRUE"):
        return True
    if raw in ("false", "False", "FALSE"):
        return False
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        return raw[1:-1]
    if raw.startswith("[") and raw.endswith("]"):
        inner = raw[1:-1].strip()
        return [] if not inner else [_yaml_scalar(p) for p in inner.split(",")]
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def _parse_yaml_subset(text: str) -> dict:
    """Parse the small YAML subset the example template uses (nested
    maps by indentation, block sequences, inline lists, scalars,
    ``#`` comments). This is stdlib-only on purpose: PyYAML is not in
    ``requirements.txt`` and the test venv, so the adapter must not
    depend on it. Anything outside the subset raises ValueError
    instead of silently mis-parsing — a config that cannot be read
    exactly is refused, not guessed at."""
    root: dict = {}
    stack: list[tuple[int, object]] = [(-1, root)]  # (indent, container)
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if "\t" in line[:indent]:
            raise ValueError(f"YAML line {lineno}: tabs are not allowed")
        content = line.strip()
        # Strip a trailing comment (only when preceded by a space and
        # not inside quotes — the template keeps comments on own lines
        # or after a scalar, so a simple split is exact here).
        if " #" in content and not content.startswith(('"', "'")):
            content = content.split(" #", 1)[0].rstrip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        if not stack:
            raise ValueError(f"YAML line {lineno}: bad indentation")
        parent = stack[-1][1]
        if content.startswith("- "):
            if not isinstance(parent, list):
                raise ValueError(f"YAML line {lineno}: sequence item "
                                 f"outside a sequence")
            parent.append(_yaml_scalar(content[2:]))
            continue
        if ":" not in content:
            raise ValueError(f"YAML line {lineno}: expected 'key: value'")
        key, _, rest = content.partition(":")
        key, rest = key.strip(), rest.strip()
        if not key:
            raise ValueError(f"YAML line {lineno}: empty key")
        if isinstance(parent, list):
            raise ValueError(f"YAML line {lineno}: mapping key inside a sequence")
        if rest == "":
            # Nested block: a map, unless the next non-empty line is a
            # sequence item — decided lazily by peeking ahead.
            nxt = None
            for following in text.splitlines()[lineno:]:
                if following.strip() and not following.lstrip().startswith("#"):
                    nxt = following
                    break
            if nxt is not None and nxt.strip().startswith("- "):
                parent[key] = []
                stack.append((indent, parent[key]))
            else:
                parent[key] = {}
                stack.append((indent, parent[key]))
        else:
            parent[key] = _yaml_scalar(rest)
    return root


def load_rules(path) -> PropFirmRules:
    """Load rules from a config file: ``.yaml`` / ``.yml`` (subset
    parser above) or ``.json``. Unknown keys raise — see from_dict.
    No firm rules are ever hardcoded here."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"prop-firm config not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        return PropFirmRules.from_yaml_text(text)
    if p.suffix.lower() == ".json":
        return PropFirmRules.from_dict(json.loads(text))
    raise ValueError(f"unsupported prop-firm config suffix: {p.suffix!r} "
                     "(use .yaml/.yml or .json)")


# ------------------------------------------------------------ the adapter
class PropFirmAdapter:
    """Enforces one ``PropFirmRules`` set on NEW positions, AFTER
    SURVIVOR. ``check_order`` is the entry point; ``update_equity``
    must be called on every equity observation (it is what maintains
    peaks and detects drawdown breaches — a breach seen on equity
    alone latches even with no order pending, like SURVIVOR's eager
    halt check)."""

    def __init__(self, rules: PropFirmRules | None = None,
                 initial_capital: float = 1000.0,
                 macro_provider=None):
        self.rules = rules or PropFirmRules()
        self.initial_capital = float(initial_capital)
        self.macro_provider = macro_provider  # Stage 4 MacroProvider or None
        self.equity = float(initial_capital)
        self.peak = float(initial_capital)
        self.day_start = float(initial_capital)
        self.day_peak = float(initial_capital)
        self._day: int | None = None
        self.positions: dict[str, float] = {}  # symbol -> notional
        self.trading_days: set[int] = set()
        self.day_pnl: dict[int, float] = {}
        self.breaches: list[dict] = []   # latched, in order
        self.events: list[dict] = []
        self.target_reached = False
        self.target_reached_ts: float | None = None
        self.blocked_trades: list[dict] = []
        self.n_checked = 0
        self.n_blocked = 0

    # -------------------------------------------------------- state
    def _breach(self, rule: str, detail: str, ts: float) -> dict:
        rec = {"rule": rule, "ts": float(ts), "equity": round(self.equity, 4),
               "detail": detail}
        if not any(b["rule"] == rule for b in self.breaches):
            self.breaches.append(rec)
            self.events.append({"kind": "breach", **rec})
        return rec

    def update_equity(self, equity: float, ts: float) -> list[dict]:
        """Feed one equity observation (event time). Maintains peaks,
        rolls the day, and latches drawdown breaches. Returns the
        breaches newly recorded by this observation (possibly empty).
        A drawdown breach is detected here, not only when an order is
        attempted — the halt must already be in force when the next
        decision arrives."""
        equity = float(equity)
        ts = float(ts)
        day = event_day(ts)
        if self._day is None:
            self._day = day
        elif day != self._day:
            self._day = day
            self.day_start = equity
            self.day_peak = equity
        self.equity = equity
        self.peak = max(self.peak, equity)
        self.day_peak = max(self.day_peak, equity)
        new: list[dict] = []
        r = self.rules
        if r.enabled and r.daily_dd_enabled:
            ref = self.day_peak if r.daily_dd_trailing else self.day_start
            dd = (ref - equity) / ref if ref > 0 else 0.0
            if dd > r.daily_dd_limit:
                kind = "trailing" if r.daily_dd_trailing else "static"
                new.append(self._breach(
                    "daily_drawdown",
                    f"{kind} daily drawdown {dd:.2%} > limit {r.daily_dd_limit:.2%} "
                    f"(ref {ref:.2f}, equity {equity:.2f})", ts))
        if r.enabled and r.overall_dd_enabled:
            ref = self.peak if r.overall_dd_trailing else self.initial_capital
            dd = (ref - equity) / ref if ref > 0 else 0.0
            if dd > r.overall_dd_limit:
                kind = "trailing" if r.overall_dd_trailing else "static"
                new.append(self._breach(
                    "overall_drawdown",
                    f"{kind} overall drawdown {dd:.2%} > limit {r.overall_dd_limit:.2%} "
                    f"(ref {ref:.2f}, equity {equity:.2f})", ts))
        if r.enabled and r.profit_target_enabled and not self.target_reached:
            if equity >= self.initial_capital * (1.0 + r.profit_target):
                self.target_reached = True
                self.target_reached_ts = ts
                self.events.append({"kind": "profit_target_reached",
                                    "ts": ts, "equity": round(equity, 4),
                                    "target": r.profit_target})
        return new

    @property
    def breached(self) -> bool:
        return bool(self.breaches)

    def manual_reset(self, actor: str = "operator") -> dict:
        """THE defined un-breach path (SURVIVOR's manual-resume
        discipline): clears latched breaches and re-anchors the peaks
        at the current equity. The breach stays in ``events`` /
        ``breaches`` history — it is acknowledged, not erased."""
        ev = {"kind": "manual_reset", "actor": actor,
              "equity": round(self.equity, 4),
              "cleared_breaches": [b["rule"] for b in self.breaches]}
        self.breaches = []
        self.peak = self.equity
        self.day_peak = self.equity
        self.day_start = self.equity
        self.events.append(ev)
        return ev

    # -------------------------------------------------------- time rules
    def weekend_blocked(self, ts: float) -> tuple[bool, str]:
        """True when ``ts`` (event time, UTC) falls in the weekend
        window: Friday from ``friday_close_hour``:00, all of Saturday
        and Sunday, Monday before ``monday_open_hour``:00."""
        if not (self.rules.enabled and self.rules.weekend_enabled):
            return False, ""
        weekday, hour, _ = _utc_parts(ts)
        if weekday == 4 and hour >= self.rules.friday_close_hour:
            return True, (f"weekend window: Friday after "
                         f"{self.rules.friday_close_hour:02d}:00 UTC")
        if weekday in (5, 6):
            return True, "weekend window: Saturday/Sunday (UTC)"
        if weekday == 0 and hour < self.rules.monday_open_hour:
            return True, (f"weekend window: Monday before "
                         f"{self.rules.monday_open_hour:02d}:00 UTC")
        return False, ""

    def news_status(self, ts: float) -> dict:
        """News restriction at ``ts``. With no calendar data the rule
        is inert and says so (``available: False``); with data it
        blocks new positions within ``news_window_s`` either side of
        a high-impact event (``news_impacts``)."""
        r = self.rules
        if not (r.enabled and r.news_enabled):
            return {"enforced": False, "available": None, "blocked": False,
                    "reason": "news rule disabled"}
        provider = self.macro_provider
        if provider is None or not getattr(provider, "available", False):
            return {"enforced": False, "available": False, "blocked": False,
                    "reason": "no calendar data: no macro provider "
                              "configured — news rule cannot be enforced "
                              "and is not claimed as passed"}
        blocked = []
        for ev in provider.events():
            if str(ev.get("impact", "low")) not in r.news_impacts:
                continue
            ev_ts = float(ev.get("ts", 0.0))
            if abs(float(ts) - ev_ts) <= r.news_window_s:
                blocked.append(ev)
        if blocked:
            titles = ", ".join(str(e.get("title", "?")) for e in blocked)
            return {"enforced": True, "available": True, "blocked": True,
                    "reason": f"within {r.news_window_s:.0f}s of high-impact "
                              f"event(s): {titles}",
                    "events": blocked}
        return {"enforced": True, "available": True, "blocked": False,
                "reason": "no high-impact event within the window"}

    def flat_before_weekend(self) -> list[str]:
        """Symbols with open positions that should be flat before the
        weekend cutoff (only when ``flat_before_weekend`` is set).
        The adapter REPORTS them; it never closes anything."""
        if not (self.rules.enabled and self.rules.weekend_enabled
                and self.rules.flat_before_weekend):
            return []
        return sorted(self.positions)

    # -------------------------------------------------------- positions
    def note_fill(self, symbol: str, side: int, qty: float, price: float,
                  kind: str = "open", ts: float = 0.0) -> None:
        """Track a position from an EXECUTION fill (same contract as
        SURVIVOR.on_fill: ``qty`` is the FILLED qty). An open also
        counts the event-time day as a trading day."""
        symbol = symbol.upper()
        if kind == "open":
            if qty <= 0:
                return
            cur = self.positions.get(symbol, 0.0)
            self.positions[symbol] = cur + abs(float(qty) * float(price))
            self.trading_days.add(event_day(ts))
        elif kind == "close":
            self.positions.pop(symbol, None)

    def note_close_pnl(self, ts: float, pnl: float) -> None:
        """Accumulate realized PnL per event-time day (consistency)."""
        day = event_day(ts)
        self.day_pnl[day] = self.day_pnl.get(day, 0.0) + float(pnl)
        self.trading_days.add(day)

    def consistency(self) -> dict:
        """The consistency check: largest single-day profit share of
        total profit. Only meaningful when total profit > 0; otherwise
        ``applicable: False`` (and the challenge cannot pass on profit
        anyway — the rule is not what fails it)."""
        r = self.rules
        total = sum(self.day_pnl.values())
        if total <= 0:
            return {"applicable": False, "total_profit": round(total, 4),
                    "max_day_share": None, "violated": False,
                    "reason": "total profit is not positive"}
        best_day = max(self.day_pnl, key=lambda d: self.day_pnl[d])
        share = self.day_pnl[best_day] / total
        violated = bool(r.enabled and r.consistency_enabled
                        and share > r.max_day_share)
        return {"applicable": True, "total_profit": round(total, 4),
                "max_day": best_day,
                "max_day_profit": round(self.day_pnl[best_day], 4),
                "max_day_share": round(share, 4),
                "limit": r.max_day_share,
                "violated": violated,
                "reason": (f"day {best_day} contributed {share:.1%} of "
                           f"total profit (limit {r.max_day_share:.0%})"
                           if violated else
                           f"max single-day share {share:.1%} within "
                           f"limit {r.max_day_share:.0%}")}

    # -------------------------------------------------------- order gate
    def check_new_position(self, symbol: str, notional: float, ts: float,
                           equity: float | None = None) -> dict:
        """Gate ONE new position (after SURVIVOR approved it). Returns
        the same shape as ``Survivor.check_order``: ``approved``,
        ``veto_reason``, ``reasons``. ``equity`` defaults to the last
        equity seen by ``update_equity``."""
        r = self.rules
        eq = float(self.equity if equity is None else equity)
        out: dict = {"approved": False, "veto_reason": None,
                     "reasons": [], "rule_checks": {}}
        if not r.enabled:
            out["approved"] = True
            out["reasons"].append("prop-firm adapter disabled: pass-through")
            return out
        self.n_checked += 1
        if self.breached:
            first = self.breaches[0]
            out["veto_reason"] = f"prop-firm breach latched: {first['rule']}"
            out["reasons"].append(
                f"veto: latched {first['rule']} breach ({first['detail']}) — "
                f"manual reset required")
            out["rule_checks"]["drawdown_breach"] = False
            self._record_block(symbol, ts, out["veto_reason"])
            return out
        # Time rules first (cheap, no market state).
        blocked, why = self.weekend_blocked(ts)
        out["rule_checks"]["weekend"] = not blocked
        if blocked:
            out["veto_reason"] = f"weekend restriction: {why}"
            out["reasons"].append(f"veto: {out['veto_reason']}")
            self._record_block(symbol, ts, out["veto_reason"])
            return out
        news = self.news_status(ts)
        out["rule_checks"]["news"] = not news["blocked"]
        if news["blocked"]:
            out["veto_reason"] = f"news restriction: {news['reason']}"
            out["reasons"].append(f"veto: {out['veto_reason']}")
            self._record_block(symbol, ts, out["veto_reason"])
            return out
        # Leverage (independent of SURVIVOR's cap; the stricter binds).
        if r.max_leverage_enabled and eq > 0:
            lev = abs(float(notional)) / eq
            out["rule_checks"]["leverage"] = lev <= r.max_leverage
            if lev > r.max_leverage:
                out["veto_reason"] = (
                    f"max leverage {r.max_leverage}x exceeded "
                    f"(notional {abs(notional):.2f} / equity {eq:.2f} = {lev:.2f}x)")
                out["reasons"].append(f"veto: {out['veto_reason']}")
                self._record_block(symbol, ts, out["veto_reason"])
                return out
        # Position limits.
        if r.position_limits_enabled:
            symbol = symbol.upper()
            sym_not = abs(float(notional)) + self.positions.get(symbol, 0.0)
            total_not = abs(float(notional)) + sum(self.positions.values())
            checks = {
                "per_symbol": sym_not <= r.max_symbol_notional * eq,
                "total": total_not <= r.max_total_notional * eq,
                "open_positions": len(self.positions) + (0 if symbol in self.positions else 1) <= r.max_open_positions,
            }
            out["rule_checks"]["position_limits"] = checks
            if not checks["per_symbol"]:
                out["veto_reason"] = (
                    f"per-symbol notional cap {r.max_symbol_notional:.0%} "
                    f"exceeded ({sym_not:.2f} vs budget "
                    f"{r.max_symbol_notional * eq:.2f})")
            elif not checks["total"]:
                out["veto_reason"] = (
                    f"total notional cap {r.max_total_notional:.0%} "
                    f"exceeded ({total_not:.2f} vs budget "
                    f"{r.max_total_notional * eq:.2f})")
            elif not checks["open_positions"]:
                out["veto_reason"] = (
                    f"max open positions {r.max_open_positions} reached "
                    f"({len(self.positions)} open)")
            if out["veto_reason"]:
                out["reasons"].append(f"veto: {out['veto_reason']}")
                self._record_block(symbol, ts, out["veto_reason"])
                return out
        out["approved"] = True
        out["reasons"].append("prop-firm rules: approved")
        return out

    def _record_block(self, symbol: str, ts: float, reason: str) -> None:
        self.n_blocked += 1
        self.blocked_trades.append(
            {"symbol": str(symbol), "ts": float(ts), "reason": reason})

    def check_order(self, survivor_result: dict, symbol: str,
                    notional: float, ts: float,
                    equity: float | None = None) -> dict:
        """THE entry point: SURVIVOR's ``check_order`` result + the
        order's symbol / notional / event-time ts. Approved only when
        BOTH approve. A SURVIVOR veto is returned unchanged (the
        adapter adds its own reason, it never overrides SURVIVOR's),
        and an adapter approval without a SURVIVOR approval is NOT
        an approval — ``approved`` stays False."""
        surv_approved = bool((survivor_result or {}).get("approved"))
        out: dict = {"approved": False,
                     "survivor_approved": surv_approved,
                     "propfirm_approved": False,
                     "veto_reason": None, "reasons": [],
                     "rule_checks": {}}
        if not surv_approved:
            out["veto_reason"] = (survivor_result or {}).get("veto_reason") \
                or "SURVIVOR veto"
            out["reasons"].append(
                f"veto: SURVIVOR ({out['veto_reason']}) — adapter never "
                f"overrides a SURVIVOR veto")
            return out
        prop = self.check_new_position(symbol, notional, ts, equity=equity)
        out["propfirm_approved"] = bool(prop["approved"])
        out["rule_checks"] = prop.get("rule_checks", {})
        out["reasons"].extend(prop["reasons"])
        if not prop["approved"]:
            out["veto_reason"] = prop.get("veto_reason")
            return out
        out["approved"] = True
        return out

    # -------------------------------------------------------- challenge verdict
    def challenge_status(self) -> dict:
        """Challenge verdict on the state seen so far. ``passed`` needs
        ALL of: no breach, profit target reached, min trading days met,
        consistency not violated. News is reported separately: with no
        calendar data it is ``unevaluated`` (never passed, never
        failed). ``pending`` means no failure yet but the target /
        min-days are not met — the challenge is still running."""
        r = self.rules
        cons = self.consistency()
        if not r.news_enabled:
            news_eval = "not enabled"
        elif self.macro_provider is None or not getattr(
                self.macro_provider, "available", False):
            news_eval = "unevaluated (no calendar data)"
        else:
            news_eval = "evaluated"
        failures = []
        if self.breaches:
            failures.append(f"breach: {self.breaches[0]['rule']}")
        if r.profit_target_enabled and not self.target_reached:
            failures.append("profit target not reached")
        if r.min_days_enabled and len(self.trading_days) < r.min_trading_days:
            failures.append(
                f"min trading days not met ({len(self.trading_days)} < "
                f"{r.min_trading_days})")
        if cons["violated"]:
            failures.append(f"consistency violated: {cons['reason']}")
        binding = self.breaches[0]["rule"] if self.breaches else (
            failures[0] if failures else None)
        if self.breaches or cons["violated"]:
            verdict = "failed"
        elif not failures:
            verdict = "passed"
        else:
            verdict = "pending"
        return {
            "verdict": verdict,
            "binding_rule": binding,
            "failures": failures,
            "breaches": [dict(b) for b in self.breaches],
            "profit_target_reached": self.target_reached,
            "profit_target_reached_ts": self.target_reached_ts,
            "equity": round(self.equity, 4),
            "peak_equity": round(self.peak, 4),
            "trading_days": len(self.trading_days),
            "min_trading_days": r.min_trading_days if r.min_days_enabled else None,
            "min_days_met": (len(self.trading_days) >= r.min_trading_days
                             if r.min_days_enabled else None),
            "consistency": cons,
            "news_evaluation": news_eval,
            "n_checked": self.n_checked, "n_blocked": self.n_blocked,
            "open_positions": dict(self.positions),
            "flat_before_weekend": self.flat_before_weekend(),
        }

    # -------------------------------------------------------- persistence
    def state_dict(self) -> dict:
        return {"version": 1, "rules": self.rules.to_dict(),
                "initial_capital": self.initial_capital,
                "equity": self.equity, "peak": self.peak,
                "day_start": self.day_start, "day_peak": self.day_peak,
                "day": self._day, "positions": dict(self.positions),
                "trading_days": sorted(self.trading_days),
                "day_pnl": {str(k): v for k, v in self.day_pnl.items()},
                "breaches": list(self.breaches),
                "events": list(self.events),
                "target_reached": self.target_reached,
                "target_reached_ts": self.target_reached_ts,
                "blocked_trades": list(self.blocked_trades),
                "n_checked": self.n_checked, "n_blocked": self.n_blocked}

    @classmethod
    def from_state(cls, d: dict) -> "PropFirmAdapter":
        obj = cls(rules=PropFirmRules.from_dict(d.get("rules") or {}),
                  initial_capital=float(d.get("initial_capital", 1000.0)))
        obj.equity = float(d.get("equity", obj.initial_capital))
        obj.peak = float(d.get("peak", obj.equity))
        obj.day_start = float(d.get("day_start", obj.equity))
        obj.day_peak = float(d.get("day_peak", obj.equity))
        obj._day = d.get("day")
        obj.positions = {str(k): float(v) for k, v in (d.get("positions") or {}).items()}
        obj.trading_days = set(int(x) for x in (d.get("trading_days") or []))
        obj.day_pnl = {int(k): float(v) for k, v in (d.get("day_pnl") or {}).items()}
        obj.breaches = list(d.get("breaches") or [])
        obj.events = list(d.get("events") or [])
        obj.target_reached = bool(d.get("target_reached", False))
        obj.target_reached_ts = d.get("target_reached_ts")
        obj.blocked_trades = list(d.get("blocked_trades") or [])
        obj.n_checked = int(d.get("n_checked", 0))
        obj.n_blocked = int(d.get("n_blocked", 0))
        return obj


# ------------------------------------------------------------ backtest validation
def validate_challenge(trades, equity_curve, rules=None,
                       initial_capital=1000.0, macro_provider=None,
                       data_provenance="synthetic"):
    """Validate a rule set against a backtest (Stage 10 framework).

    ``trades``: dicts with ``open_ts``, ``close_ts``, ``pnl``, ``qty``,
    ``entry``, ``symbol`` (the Stage 10 ledger shape). ``equity_curve``:
    list of ``(ts, equity)`` in chronological order (the Stage 10
    per-fold equity curves, chained). The adapter replays the run:
    every equity point feeds ``update_equity``; every trade open is
    gated by ``check_new_position``; blocked trades are counted with
    their foregone PnL (their PnL is what the unfiltered run made on
    them — the cost of the rules, measured on the same data).

    Returns a report dict: challenge verdict, binding rule (first
    rule to block a trade or breach, chronologically), blocked-trade
    list, metrics with vs without the rules (``compute_metrics`` from
    the Stage 10 framework), and the foregone profit. This is a
    MEASUREMENT on the given data, not a claim about any real prop
    firm — the data here is synthetic and the rules are the example
    template unless the caller passes others.

    EQUITY-PATH NOTE (approximation, stated not hidden): the replay
    gates trades against a FILTERED equity path. The input curve is
    the unfiltered run's equity; at each point the filtered equity is
    ``curve_eq - drift`` where ``drift`` is (unfiltered closed PnL so
    far) minus (admitted closed PnL so far) — i.e. blocked trades'
    realized PnL is removed, while the intraday shape (including the
    open position's mark) is kept. One residual: while a BLOCKED trade
    would have been open, the unfiltered curve still carries its
    unrealized mark, which the filtered path cannot remove exactly
    (bounded by one trade's open PnL; the backtest's trades last
    ~30 ticks). The verdict is computed on the filtered path, but the
    intraday marks of blocked trades leak in by at most that residual.
    """
    from .backtesting import compute_metrics

    rules = rules or PropFirmRules()
    adapter = PropFirmAdapter(rules=rules, initial_capital=initial_capital,
                              macro_provider=macro_provider)
    trades = sorted(trades, key=lambda t: t["open_ts"])
    curve = sorted((float(ts), float(eq)) for ts, eq in equity_curve)
    if not curve:
        raise ValueError("validate_challenge needs a non-empty equity curve")
    opens: dict[float, list] = {}
    closes: dict[float, list] = {}
    for t in trades:
        opens.setdefault(float(t["open_ts"]), []).append(t)
        closes.setdefault(float(t["close_ts"]), []).append(t)
    admitted, blocked = [], []
    admitted_ids: set[int] = set()
    foregone = 0.0
    unfiltered_closed = 0.0   # closed PnL of ALL trades up to now
    admitted_closed = 0.0     # closed PnL of ADMITTED trades up to now
    for ts, eq in curve:
        # Closes at this ts settle first (their PnL is realized now).
        for t in closes.get(ts, []):
            unfiltered_closed += float(t.get("pnl", 0.0))
            if id(t) in admitted_ids:
                admitted_closed += float(t.get("pnl", 0.0))
                adapter.note_close_pnl(ts, float(t.get("pnl", 0.0)))
                adapter.note_fill(str(t.get("symbol", "BTCUSDT")),
                                  int(t.get("side", 1)),
                                  float(t.get("qty", 0.0)),
                                  float(t.get("entry", 0.0)),
                                  kind="close", ts=ts)
        drift = unfiltered_closed - admitted_closed
        filtered_eq = eq - drift
        adapter.update_equity(filtered_eq, ts)
        for t in opens.get(ts, []):
            notional = abs(float(t.get("qty", 0.0))) * abs(float(t.get("entry", 0.0)))
            res = adapter.check_new_position(
                str(t.get("symbol", "BTCUSDT")), notional, ts,
                equity=filtered_eq)
            if res["approved"]:
                admitted.append(t)
                admitted_ids.add(id(t))
                adapter.note_fill(str(t.get("symbol", "BTCUSDT")),
                                  int(t.get("side", 1)),
                                  float(t.get("qty", 0.0)),
                                  float(t.get("entry", 0.0)),
                                  kind="open", ts=ts)
            else:
                blocked.append({**t, "block_reason": res.get("veto_reason")})
                foregone += float(t.get("pnl", 0.0))
    # A trade whose close falls AFTER the last curve point still counts
    # in the filtered accounting (its PnL is known from the ledger).
    for t in admitted:
        if t["close_ts"] > curve[-1][0]:
            adapter.note_close_pnl(float(t["close_ts"]), float(t.get("pnl", 0.0)))
    status = adapter.challenge_status()
    binding_events = []
    for b in adapter.blocked_trades:
        binding_events.append((b["ts"], b["reason"]))
    for b in adapter.breaches:
        binding_events.append((b["ts"], f"breach: {b['rule']}"))
    binding_events.sort(key=lambda x: x[0])
    metrics_all = compute_metrics(trades, initial_capital=initial_capital)
    metrics_admitted = compute_metrics(admitted, initial_capital=initial_capital)
    return {
        "data_provenance": data_provenance,
        "rules": rules.to_dict(),
        "challenge": status,
        "binding_rule": (binding_events[0][1] if binding_events
                         else status.get("binding_rule")),
        "first_binding_ts": (binding_events[0][0] if binding_events else None),
        "n_trades_unfiltered": len(trades),
        "n_trades_admitted": len(admitted),
        "n_trades_blocked": len(blocked),
        "blocked_trades": [{"open_ts": b.get("open_ts"), "symbol": b.get("symbol"),
                            "pnl": b.get("pnl"),
                            "block_reason": b.get("block_reason")}
                           for b in blocked],
        "foregone_pnl": round(foregone, 4),
        "net_pnl_unfiltered": metrics_all["net_pnl"],
        "net_pnl_admitted": metrics_admitted["net_pnl"],
        "metrics_unfiltered": metrics_all,
        "metrics_admitted": metrics_admitted,
        "unfiltered_equity_final": round(curve[-1][1], 4),
        "filtered_equity_final": round(adapter.equity, 4),
    }
