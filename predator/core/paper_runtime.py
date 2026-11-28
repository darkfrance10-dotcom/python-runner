"""Stage 8 — integrated v2 paper trading runtime (Part 10).

One entry point for the complete PAPER system:

    DataLayer (Stage 1: OKX perps primary, Bybit WS secondary, Binance
    Vision spot anchor — starts safely with any subset of feeds, incl.
    zero) -> typed events -> LiveFeed (per-second core Ticks) -> the
    agent system (build_system + Orchestrator.run/step) -> the full
    decision path (RADAR -> FLOW / LIQUIDITY -> QUANT / PREDICTOR
    multi-horizon + regime -> HUNTER -> EVALUATOR -> ARBITER ->
    SURVIVOR -> EXECUTION) -> simulated lifecycle (entries, exits,
    fees, slippage, funding, partial fills, position management,
    realized / unrealized P&L, equity, drawdown) with the complete
    trade ledger.

Three modes (one launch command each — see ``run_paper_v2.py``):
- ``synthetic``: deterministic synthetic ticks (tests / demos).
- ``recorded``: Stage 1 deterministic replay of a JSONL recording
  (same event order / timestamps — the same code path as live).
- ``live``: real adapters via the DataLayer; raw events are recorded
  to the Stage 1 raw store by the DataLayer itself, so real-data
  accumulation for Stage 10 starts with the first live run.
  Operator-only: never used in unit tests (tests use canned adapters).

PAPER ONLY: the runtime builds its ``Config`` from the environment
(``TRADING_MODE`` / ``LIVE_TRADING_ENABLED`` / ``INITIAL_CAPITAL``)
and ``Config`` raises on anything but PAPER. There is no live
order-placement code path anywhere in this module or in the agents.

Persistence across 6 h relays (audit F-02 / F-03): all stateful agents
save to the versioned state store under ``state_dir`` (default
``state/predator/``) — positions, working orders, trade ledger,
equity / drawdown / daily-loss budgets + halt state, learned state
(logit weights, calibration, skill pairs, HMM params, correlation
matrix), MEMORY patterns, EVALUATOR outcomes — periodically
(``save_every_ticks``) and on shutdown. A fresh runtime constructed on
the same ``state_dir`` resumes exactly where the previous one stopped
(proven by the relay test in ``tests/test_paper_runtime_stage8.py``).

Wiring closed in this stage:
- RADAR perps Funding events -> ``market.funding`` on the bus ->
  ``FundingLedger.accrue`` (a ``None`` rate is recorded as unavailable
  and charges 0 — never invented).
- Per-feed ``data_ok`` into the engine gate: RADAR's ``feed_health``
  reaches QUANT, which forces its heads observe-only while its feed
  is down (Stage 3 monitor path); SURVIVOR's feed-outage halt is the
  second line (Stage 6).
- Error counting: agent errors counted by the orchestrator are polled
  after every tick and fed to SURVIVOR's ``record_error`` (5
  consecutive errors -> emergency halt); adapter/stream failures in
  live mode are counted the same way. ``record_error`` / ``record_ok``
  are also the runtime's public entry points for operator / Telegram
  error reports (Stage 12).

Stage 12 additions: ``propfirm_config`` enables the prop-firm adapter
AFTER SURVIVOR (disabled by default — see ``SurvivorAgent.propfirm``);
Telegram /shutdown and /restart set ``_shutdown_requested`` /
``_restart_requested``, polled every tick so the loop stops cleanly
after the current tick (state persisted by ``stop()``).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from pathlib import Path

from data.feed import DataLayer
from data.replay import replay_files
from data.state_store import StateStore
from data.store import repo_root

from .agents.messages import TOPIC_FUNDING, new_message
from .agents.system import build_system
from .config import Config
from .live_feed import LiveFeed
from .propfirm import PropFirmAdapter, load_rules
from .replay import synthetic

log = logging.getLogger("predator.paper_runtime")


class _RuntimeStop(Exception):
    """Internal: a Telegram /shutdown or /restart asked the run loop
    to stop after the current tick (NOT an error)."""


MODES = ("synthetic", "recorded", "live")
DEFAULT_STATE_DIR = repo_root() / "state" / "predator"

# Typed-event kinds that carry no Tick information but must reach RADAR
# (perps state / feed health) — and, for Funding, the bus.
PERPS_KINDS = ("Funding", "OpenInterest", "Liquidation", "MarkPrice", "Kline")


def config_from_env() -> Config:
    """Mandatory Part 10 config, from the environment only (no secrets,
    no hardcoded values). ``Config`` itself enforces PAPER-only and
    raises ``RuntimeError`` on any LIVE configuration."""
    mode = os.environ.get("TRADING_MODE", "PAPER")
    live = os.environ.get("LIVE_TRADING_ENABLED", "false").lower() in (
        "1", "true", "yes", "on")
    try:
        capital = float(os.environ.get("INITIAL_CAPITAL", "1000"))
    except ValueError as e:
        raise RuntimeError(f"INITIAL_CAPITAL is not a number: {e}") from e
    return Config(trading_mode=mode, live_trading_enabled=live,
                  initial_capital=capital)


class PaperRuntime:
    """The integrated v2 paper runtime (PAPER only)."""

    def __init__(self, *, mode: str = "synthetic",
                 state_dir=None, symbol: str = "BTCUSDT",
                 cfg: Config | None = None, run_id: str | None = None,
                 synthetic_seed: int = 1, synthetic_n: int = 2000,
                 synthetic_skip: int = 0, ticks=None,
                 recording_paths=None, data_layer=None, adapters=None,
                 save_every_ticks: int = 500, warmup_labels: int = 500,
                 store=None, name: str = "paper",
                 propfirm_config=None):
        if mode not in MODES and mode != "ticks":
            raise ValueError(f"unknown mode {mode!r} (expected {MODES} or 'ticks')")
        self.mode = mode
        self.symbol = symbol.upper()
        self.cfg = cfg or config_from_env()
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.state_dir = Path(state_dir) if state_dir is not None \
            else Path(DEFAULT_STATE_DIR)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._owns_store = store is None
        self.store = store or StateStore(self.state_dir / "state.db")
        self.memory_db = self.state_dir / "memory.db"
        self.orch = build_system(store=self.store, memory_db=self.memory_db,
                                 symbol=self.symbol, cfg=self.cfg,
                                 warmup_labels=warmup_labels, name=name)
        self.bus = self.orch.bus
        # Stage 12 — Telegram shutdown/restart flags (set by the panel
        # via RuntimeStateProvider; the run loop polls them every tick
        # and stops after the current tick — the engine is never killed
        # mid-tick and state is persisted by stop()).
        self._shutdown_requested = False
        self._restart_requested = False
        # Stage 12 (deferred Stage 11 item 3) — prop-firm adapter,
        # DISABLED by default; enabled only when a config file path is
        # provided. It sits AFTER SURVIVOR (wired on the SurvivorAgent)
        # and gates NEW positions only; SURVIVOR's veto stays absolute.
        self.propfirm: PropFirmAdapter | None = None
        self._propfirm_state_name = f"core_propfirm_{name}"
        if propfirm_config is not None:
            rules = load_rules(propfirm_config)
            macro_provider = self.orch.by_name["macro"].provider
            self.propfirm = PropFirmAdapter(
                rules=rules, initial_capital=self.cfg.initial_capital,
                macro_provider=macro_provider)
            self.survivor.propfirm = self.propfirm
            self._load_propfirm()
            log.info("prop-firm adapter enabled from %s "
                     "(rules: %s)", propfirm_config,
                     "enabled" if rules.enabled else "disabled")
        self.feed = LiveFeed(symbols=[self.symbol])
        self.synthetic_seed = synthetic_seed
        self.synthetic_n = synthetic_n
        self.synthetic_skip = synthetic_skip
        self._ticks_source = ticks
        self.recording_paths = ([str(p) for p in recording_paths]
                                if recording_paths else [])
        if mode == "recorded" and not self.recording_paths:
            raise ValueError("recorded mode needs recording_paths")
        if mode == "live":
            self._layer = data_layer or DataLayer(
                symbols=[self.symbol], adapters=adapters,
                raw_root=self.state_dir / "raw")
        else:
            self._layer = data_layer
        self.save_every_ticks = max(1, int(save_every_ticks))
        # Counters / observability.
        self.ticks = 0
        self.n_events = 0
        self.funding_events = 0
        self.last_funding_rate: float | None = None
        self.errors_recorded = 0
        self._last_ts = 0.0
        self._running = False
        self._stopped = False
        self._agent_errors: dict[str, int] = {}
        self._layer_available: dict[str, bool] = {}

    # ------------------------------------------------------------ lifecycle
    @property
    def radar(self):
        return self.orch.by_name["radar"]

    @property
    def survivor(self):
        return self.orch.by_name["survivor"]

    @property
    def execution(self):
        return self.orch.by_name["execution"]

    @property
    def quant(self):
        return self.orch.by_name["quant"]

    async def run(self, max_ticks: int | None = None) -> dict:
        """Run the runtime until the tick source ends or ``max_ticks`` is
        reached. Returns the final report. Stops (and persists) on any
        exit path, including KeyboardInterrupt."""
        await self.orch.start()
        self._running = True
        try:
            try:
                if self.mode == "synthetic":
                    await self._run_synthetic(max_ticks)
                elif self.mode == "ticks":
                    await self._run_ticks(max_ticks)
                elif self.mode == "recorded":
                    await self._run_recorded(max_ticks)
                elif self.mode == "live":
                    await self._run_live(max_ticks)
            except _RuntimeStop:
                # Telegram /shutdown or /restart: stop cleanly after the
                # current tick (report + persist below, as on any exit).
                log.info("runtime stopping on operator request "
                         "(shutdown=%s restart=%s)",
                         self._shutdown_requested, self._restart_requested)
        finally:
            # Flush complete ticks the LiveFeed still holds, then build
            # the report BEFORE stop() closes the databases (report reads
            # MEMORY row counts), then stop (which persists every agent).
            if self.mode in ("recorded", "live"):
                for sym, tick in self.feed.flush(self._last_ts + 1):
                    await self._step_tick(sym, tick)
            rep = self.report()
            await self.stop()
        return rep

    async def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._running = False
        try:
            await self.orch.stop()
        finally:
            self.save()
            for agent in self.orch.agents:
                close = getattr(agent, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:  # noqa: BLE001 — shutdown must not hang
                        log.exception("error closing %s", agent.name)
            if self._layer is not None and self.mode == "live":
                try:
                    await self._layer.stop()
                except Exception:  # noqa: BLE001
                    log.exception("error stopping the data layer")
            if self._owns_store:
                self.store.close()

    def save(self, run_id: str | None = None) -> None:
        """Persist every stateful agent (periodic + shutdown saves)."""
        for agent in self.orch.agents:
            fn = getattr(agent, "save", None)
            if callable(fn):
                try:
                    fn(run_id or self.run_id)
                except Exception:  # noqa: BLE001 — one bad row never kills the run
                    log.exception("error saving %s", agent.name)
        self._save_propfirm(run_id or self.run_id)

    # ------------------------------------------------------------ prop-firm persistence (Stage 12)
    def _save_propfirm(self, run_id: str = "") -> None:
        if self.propfirm is None:
            return
        try:
            self.store.save_state(
                self._propfirm_state_name, 1,
                json.dumps({"version": 1,
                            "adapter": self.propfirm.state_dict()}), run_id)
        except Exception:  # noqa: BLE001 — one bad row never kills the run
            log.exception("error saving prop-firm adapter state")

    def _load_propfirm(self) -> None:
        if self.propfirm is None:
            return
        try:
            rec = self.store.load_state(self._propfirm_state_name,
                                        expected_version=1)
        except Exception:  # noqa: BLE001 — a bad row starts fresh, never crashes
            log.warning("prop-firm: stored state unreadable; starting fresh")
            return
        if rec is None:
            return
        try:
            d = rec.payload_json()
            if d.get("version") == 1 and d.get("adapter") is not None:
                self.propfirm = PropFirmAdapter.from_state(d["adapter"])
                self.survivor.propfirm = self.propfirm
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            log.warning("prop-firm: stored payload unusable (%s); "
                        "starting fresh", e)

    # ------------------------------------------------------------ error counting (Stage 8)
    def record_error(self, source: str = "unknown") -> dict | None:
        """Count one consecutive error against SURVIVOR (5 -> emergency
        halt). The runtime calls this on adapter / stream / engine
        errors; the orchestrator's per-agent error counters are polled
        after every tick (``_poll_agent_errors``)."""
        self.errors_recorded += 1
        return self.survivor.record_error(source=source, ts=self._last_ts)

    def record_ok(self) -> None:
        self.survivor.record_ok()

    def _poll_agent_errors(self) -> None:
        """Feed orchestrator-counted agent errors into SURVIVOR, so a
        repeatedly failing agent trips the repeated-errors halt."""
        for name, h in self.orch.health()["agents"].items():
            prev = self._agent_errors.get(name, 0)
            cur = int(h["errors"])
            if cur > prev:
                for _ in range(cur - prev):
                    self.record_error(f"agent:{name}")
            self._agent_errors[name] = cur

    def _poll_layer_health(self) -> None:
        """Live mode: an adapter flipping available -> down is a stream
        error (SURVIVOR's feed-outage halt covers the sustained case via
        RADAR; this counts the transition itself)."""
        if self._layer is None:
            return
        try:
            health = self._layer.health()["feeds"]
        except Exception:  # noqa: BLE001 — health polling never breaks the loop
            return
        for key, h in health.items():
            avail = bool(h.get("available", True))
            prev = self._layer_available.get(key)
            if prev is True and avail is False:
                self.record_error(f"feed:{key} down")
            self._layer_available[key] = avail

    # ------------------------------------------------------------ tick sources
    async def _run_synthetic(self, max_ticks: int | None) -> None:
        # ``synthetic_n`` is the number of ticks to RUN after the skip:
        # generate skip+n so `--ticks 44 --skip 86` steps ticks 86..129
        # (generating only n ticks and skipping all of them stepped 0 —
        # caught by the CLI relay check, Stage 8).
        n = 0
        total = self.synthetic_skip + self.synthetic_n
        for tick in synthetic(self.synthetic_seed, total):
            if n < self.synthetic_skip:
                n += 1
                continue
            n += 1
            self._last_ts = max(self._last_ts, float(tick.ts))
            await self._step_tick(self.symbol, tick)
            if max_ticks is not None and self.ticks >= max_ticks:
                return

    async def _run_ticks(self, max_ticks: int | None) -> None:
        """Test/maintenance source: an explicit iterable of core Ticks
        (hand-built books — the Stage 7 planted-edge pattern)."""
        for tick in (self._ticks_source or []):
            self._last_ts = max(self._last_ts, float(tick.ts))
            await self._step_tick(self.symbol, tick)
            if max_ticks is not None and self.ticks >= max_ticks:
                return

    async def _run_recorded(self, max_ticks: int | None) -> None:
        for ev in replay_files(self.recording_paths):
            self._last_ts = max(self._last_ts, float(ev.ts))
            await self._route_event(ev)
            if max_ticks is not None and self.ticks >= max_ticks:
                return

    async def _run_live(self, max_ticks: int | None) -> None:
        assert self._layer is not None
        await self._layer.start()
        try:
            async for ev in self._layer.events():
                if not self._running:
                    break
                self._last_ts = max(self._last_ts, float(ev.ts))
                await self._route_event(ev)
                self._poll_layer_health()
                if max_ticks is not None and self.ticks >= max_ticks:
                    return
        finally:
            # The layer itself is stopped in stop(); this only ends the
            # event loop when max_ticks / an external stop fires.
            pass

    # ------------------------------------------------------------ event routing
    async def _route_event(self, ev) -> None:
        """One Stage 1 typed event, on the SAME code path as live: perps
        kinds reach RADAR (and Funding reaches the bus), books/trades
        build Ticks through LiveFeed. Nothing is fabricated: an event
        kind the runtime does not understand is counted and logged."""
        kind = type(ev).__name__
        self.n_events += 1
        if kind in PERPS_KINDS:
            self.radar.note_event(ev)
            if kind == "Funding":
                self.funding_events += 1
                self.last_funding_rate = ev.rate
                self.bus.publish(new_message(
                    "paper_runtime", TOPIC_FUNDING,
                    {"symbol": ev.symbol, "rate": ev.rate,
                     "ts": float(ev.ts),
                     "next_funding_ts": ev.next_funding_ts},
                    ts=float(ev.ts)))
            return
        if kind in ("BookUpdate", "Trade"):
            self.radar.note_event(ev)
            for sym, tick in self.feed.on_event(ev):
                await self._step_tick(sym, tick)
            return
        log.warning("paper runtime: unhandled event kind %r (counted, not faked)", kind)

    async def _step_tick(self, symbol: str, tick) -> None:
        if symbol != self.symbol:
            return
        await self.orch.step(tick, symbol=symbol)
        self.ticks += 1
        self._poll_agent_errors()
        if self.ticks % self.save_every_ticks == 0:
            self.save()
        # Stage 12 — Telegram /shutdown or /restart: stop after the
        # current tick (state is persisted by stop() in run()'s finally).
        if self._shutdown_requested or self._restart_requested:
            raise _RuntimeStop()

    # ------------------------------------------------------------ report
    def report(self) -> dict:
        """Full lifecycle report: equity / drawdown / ledger / funding /
        halt + learned-state summary. Every number comes from the live
        agents, never from a cached copy."""
        ex = self.execution
        sv = self.survivor
        acct = ex.acct
        pos = acct.pos
        last_mid = None
        if self.radar.last_tick is not None:
            last_mid = self.radar.last_tick.mid
        unrealized = 0.0
        if pos is not None and last_mid:
            unrealized = pos.side * (last_mid - pos.entry) * pos.qty
        equity = acct.equity
        peak = acct.peak
        drawdown = (peak - equity) / peak if peak > 0 else 0.0
        day_start = sv.sv.day_start
        daily_loss = max(0.0, (day_start - equity) / day_start) \
            if day_start > 0 else 0.0
        working = None
        if ex._working is not None:
            w, o = ex._working, ex._working.order
            working = {"order_id": o.order_id, "symbol": o.symbol,
                       "side": o.side, "qty": o.qty, "filled": w.filled,
                       "remaining": w.remaining, "order_type": o.order_type,
                       "limit_price": o.limit_price, "tif": o.tif,
                       "decision_ts": o.decision_ts, "status": w.status}
        return {
            "mode": self.mode,
            "data_provenance": ("synthetic" if self.mode == "synthetic"
                                else "synthetic (hand-built ticks)"
                                if self.mode == "ticks"
                                else "recorded" if self.mode == "recorded"
                                else "live"),
            "run_id": self.run_id,
            "symbol": self.symbol,
            "ticks": self.ticks,
            "events": self.n_events,
            "equity": round(equity, 4),
            "cash": round(acct.cash, 4),
            "peak": round(peak, 4),
            "drawdown": round(drawdown, 6),
            "daily_loss_used": round(daily_loss, 6),
            "day_start": round(day_start, 4),
            "unrealized_pnl": round(unrealized, 4),
            "fees_paid": round(acct.fees_paid, 4),
            "funding_paid": round(ex.engine.funding.total_paid, 6),
            "funding_unavailable": ex.engine.funding.unavailable,
            "funding_events": self.funding_events,
            "last_funding_rate": self.last_funding_rate,
            "funding_status": ("accrued" if self.funding_events
                               else "no funding rate seen — charged 0, never invented"),
            "position": (None if pos is None else {
                "side": pos.side, "qty": pos.qty, "entry": pos.entry,
                "stop": pos.stop, "target": pos.target,
                "open_ts": pos.open_ts}),
            "working_order": working,
            "n_fills": len(ex.fills),
            "fills": [dict(f) for f in ex.fills],
            "n_trades": len(acct.ledger),
            "ledger": [dict(t) for t in acct.ledger],
            "halted": bool(sv.sv.halted),
            "halt_reason": sv.sv.reason,
            "shutdown_requested": bool(self._shutdown_requested),
            "restart_requested": bool(self._restart_requested),
            "propfirm": (None if self.propfirm is None
                         else self.propfirm.challenge_status()),
            "propfirm_configured": self.propfirm is not None,
            "error_count": sv.sv.error_count,
            "errors_recorded": self.errors_recorded,
            "agent_errors": {n: h["errors"]
                             for n, h in self.orch.health()["agents"].items()},
            "bus_dropped": self.orch.bus.dropped,
            "skill_table": self.quant.engine.skill_table(),
            "feed_health": self.radar.health_snapshot(self._last_ts),
            "memory_rows": self._memory_rows(),
            "evaluator_outcomes": self.orch.by_name["evaluator"].evaluator.outcomes.summary(),
            "loss_analysis": self.orch.by_name["loss"].report_summary(),
        }

    def _memory_rows(self) -> int | None:
        """Row count, or None when the MEMORY database is already closed
        (report called after stop — the count is diagnostic, never a
        trading input)."""
        try:
            return self.orch.by_name["memory"].store.count()
        except Exception:  # noqa: BLE001 — closed DB after stop
            return None
