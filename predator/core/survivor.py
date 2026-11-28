"""SURVIVOR: independent risk veto. Nothing may place an order without it.

Halt semantics (Stage 2 fix — the v0 backtest never simulated a new day,
so a daily-loss halt latched at tick 127 stayed latched for the whole 40k-tick
run and the model placed 5 trades total):
- "max drawdown" is LATCHED: only a manual resume clears it (Stage 6 procedure).
- "daily loss" resets at the next day boundary: ``new_day`` clears it and
  re-anchors ``day_start``. A daily limit that never resets is a run-long
  death sentence, not a daily limit.

Stage 6 (Part 8) — the full enforcement set, still pure (no I/O, no bus):
- position sizing via ``core/sizing.py`` (risk-per-trade -> size from stop
  distance + equity, capped by leverage, per-symbol exposure, total
  exposure and correlation-adjusted exposure) — ``check_order`` is the
  single entry point the agent uses; ``size`` keeps its Stage 2 shape
  for the backtest.
- exposure limits (per-symbol + total + correlation-adjusted, from
  ``Config``) enforced on every order, from the tracked ``positions``.
- leverage restrictions (the leverage cap inside the sizing math).
- emergency halt: automatic triggers — max drawdown, daily loss, feed
  outage (``note_feed``), repeated errors (``note_error``) — plus a
  manual halt (``halt``). ALL halts latch.
- un-halt path: MANUAL RESUME ONLY (``manual_resume``) — never automatic.
  A resume clears the halt, re-anchors the day-start to the current
  equity (the peak is re-anchored by the caller, which owns it — the
  loss is acknowledged, not forgotten: the resume is a typed, logged
  event in ``halt_history``), and returns the resume event dict.
  ``new_day`` still clears ONLY a daily-loss halt.
- positions are tracked from fills (``on_fill``) so exposure survives
  across decisions; the correlation matrix (``core/correlation.py``)
  defaults to the conservative assumed 0.85 default until measured
  correlations are loaded via ``set_correlations``.
"""
from __future__ import annotations

from .correlation import CorrelationMatrix
from .sizing import size_position, stop_distance


class Survivor:
    def __init__(self, cfg):
        self.c, self.halted, self.day_start = cfg, False, cfg.initial_capital
        self.reason = ""
        self.positions: dict[str, dict] = {}  # symbol -> {side, qty, entry, notional}
        self.error_count: int = 0
        self.last_equity: float = cfg.initial_capital
        self.correlations = CorrelationMatrix.default()
        self.halt_history: list[dict] = []  # typed, logged halt/resume events
        self._event_seq = 0

    # ------------------------------------------------------------ events
    def _log_event(self, event: str, reason: str, actor: str = "system",
                   equity: float | None = None) -> dict:
        self._event_seq += 1
        ev = {"seq": self._event_seq, "event": event, "reason": reason,
              "actor": actor,
              "equity": self.last_equity if equity is None else equity}
        self.halt_history.append(ev)
        self.halt_history = self.halt_history[-50:]
        return ev

    def halt(self, reason: str, actor: str = "system",
             equity: float | None = None) -> dict:
        """Latch a halt. Idempotent: re-halting with the same reason does
        not duplicate the event."""
        if self.halted and self.reason == reason:
            return self.halt_history[-1] if self.halt_history else {}
        self.halted, self.reason = True, reason
        return self._log_event("halt", reason, actor, equity)

    def manual_resume(self, actor: str = "operator",
                      equity: float | None = None) -> dict | None:
        """THE defined un-halt path (audit F-07): manual resume only, never
        automatic. Returns the typed resume event, or None when not halted.
        Re-anchors the peak and the day-start to the current equity so the
        next ``check`` does not re-trip on the same drawdown — the loss is
        acknowledged in the logged event, not erased from the ledger (the
        ledger lives in EXECUTION / Stage 8)."""
        if not self.halted:
            return None
        eq = self.last_equity if equity is None else float(equity)
        self.last_equity = eq
        self.halted, old_reason = False, self.reason
        self.reason = ""
        self.error_count = 0
        self.day_start = eq  # re-anchor the daily budget at the resume equity
        ev = self._log_event("manual_resume",
                             f"resumed after halt ({old_reason}); "
                             f"day-start re-anchored to {eq:.2f}",
                             actor, eq)
        # The PEAK lives with the caller (the agent / account), not here:
        # the agent must set peak = equity on resume, or the next check()
        # re-trips on the same drawdown. See SurvivorAgent.manual_resume.
        return ev

    # ------------------------------------------------------------ day / limits
    def new_day(self, equity):
        self.day_start = equity
        self.last_equity = float(equity)
        if self.reason == "daily loss":
            # Daily-loss halt ends at the day boundary; max-drawdown stays latched.
            self.halted, self.reason = False, ""
            self._log_event("day_rollover",
                            "daily-loss halt cleared at day boundary")

    def check(self, equity, peak):
        # Max drawdown dominates and is sticky: once it trips, the reason
        # must never be downgraded to "daily loss" (which new_day clears).
        # (v0 overwrote the reason in the second branch, so a combined halt
        # could be cleared at the day boundary — found by the Stage 2 test.)
        self.last_equity = float(equity)
        if equity < peak * (1 - self.c.max_drawdown):
            if not (self.halted and self.reason == "max drawdown"):
                self.halt("max drawdown", equity=float(equity))
            else:
                self.halted, self.reason = True, "max drawdown"
        elif not self.halted and equity < self.day_start * (1 - self.c.daily_loss_limit):
            self.halt("daily loss", equity=float(equity))
        return not self.halted

    def size(self, equity, peak, price, stop_dist, has_position):
        """Returns approved qty (0 = veto). Stage 2 shape, kept for the
        backtest: risk size capped by leverage only."""
        if has_position or stop_dist <= 0 or not self.check(equity, peak): return 0.0
        q_risk = equity * self.c.max_risk_per_trade / stop_dist
        q_lev = equity * self.c.max_leverage / price
        return max(0.0, min(q_risk, q_lev))

    # ------------------------------------------------------------ positions
    def on_fill(self, symbol: str, side: int, qty: float, price: float,
                kind: str = "open") -> None:
        """Track a position from an EXECUTION fill (open adds, close
        removes). The agent calls this on ``order.fill``. ``qty`` MUST
        be the FILLED qty (Stage 7 fill-record fix). Repeated open fills
        for the same symbol/side (TWAP children, limit remainders)
        ACCUMULATE into one position at the weighted-average entry —
        overwriting would understate the notional after the first child."""
        symbol = symbol.upper()
        if kind == "open":
            if qty <= 0:
                return
            cur = self.positions.get(symbol)
            if cur is not None and cur["side"] == int(side):
                total = cur["qty"] + float(qty)
                cur["entry"] = (cur["qty"] * cur["entry"]
                                + float(qty) * float(price)) / total
                cur["qty"] = total
                cur["notional"] = abs(total * cur["entry"])
            else:
                self.positions[symbol] = {"side": int(side), "qty": float(qty),
                                          "entry": float(price),
                                          "notional": abs(float(qty) * float(price))}
        elif kind == "close":
            self.positions.pop(symbol, None)

    def position_notionals(self) -> dict[str, float]:
        return {s: abs(p["notional"]) for s, p in self.positions.items()}

    def total_notional(self) -> float:
        return sum(self.position_notionals().values())

    def set_correlations(self, corr: CorrelationMatrix) -> None:
        self.correlations = corr

    # ------------------------------------------------------------ emergency triggers
    def note_error(self, source: str = "unknown") -> dict | None:
        """Count a consecutive error (feed parse failure, agent exception,
        ...). At ``error_halt_threshold`` consecutive errors the system
        halts with reason 'repeated errors'. ``note_ok`` resets the count.
        Returns the halt event when the threshold trips, else None."""
        self.error_count += 1
        if self.error_count >= self.c.error_halt_threshold and not self.halted:
            return self.halt(
                f"repeated errors ({self.error_count} consecutive, last: {source})")
        return None

    def note_ok(self) -> None:
        self.error_count = 0

    def note_feed(self, data_ok: bool, staleness_s: float) -> dict | None:
        """Feed-health input: a feed that is down (not data_ok) and stale
        beyond ``feed_stale_halt_s`` halts trading with 'feed outage'.
        A merely quiet market (data_ok, any staleness) never halts."""
        if not data_ok and staleness_s > self.c.feed_stale_halt_s and not self.halted:
            return self.halt(
                f"feed outage (stale {staleness_s:.0f}s > "
                f"{self.c.feed_stale_halt_s:.0f}s)")
        return None

    # ------------------------------------------------------------ full order check
    def check_order(self, equity: float, peak: float, price: float,
                    symbol: str, sl_bps: float = 25.0,
                    intended_qty: float | None = None,
                    loss_multiplier: float = 1.0) -> dict:
        """The single enforcement entry point for a new order. Returns
        {"approved", "qty", "notional", "reasons", "caps_applied",
        "veto_reason"}. An approved qty is NEVER larger than the
        ARBITER's intended size (the arbiter's size is a ceiling;
        SURVIVOR finalizes). Every veto names its reason.

        Stage 9 — ``loss_multiplier`` scales ``risk_per_trade`` after
        losses and is GUARDED: it must satisfy ``0 < m <= 1`` or this
        raises ValueError. Losses can never raise position size (the
        loss-learning multiplier is identically 1.0 — no martingale,
        no recovery sizing); a caller passing > 1 is a bug, and it
        fails closed here instead of sizing up."""
        if not (0.0 < float(loss_multiplier) <= 1.0):
            raise ValueError(
                f"loss_multiplier must be in (0, 1], got {loss_multiplier!r} "
                "(losses must never raise position size)")
        out: dict = {"approved": False, "qty": 0.0, "notional": 0.0,
                     "reasons": [], "caps_applied": [], "veto_reason": None}
        if self.halted:
            out["veto_reason"] = self.reason or "halted"
            out["reasons"].append(f"veto: halted ({out['veto_reason']})")
            return out
        if not self.check(equity, peak):
            out["veto_reason"] = self.reason or "risk check failed"
            out["reasons"].append(f"veto: {out['veto_reason']}")
            return out
        stop_dist = stop_distance(price, sl_bps)
        sized = size_position(
            equity, price, stop_dist,
            risk_per_trade=self.c.max_risk_per_trade * float(loss_multiplier),
            max_leverage=self.c.max_leverage,
            max_symbol_exposure=self.c.max_symbol_exposure,
            max_total_exposure=self.c.max_total_exposure,
            max_correlated_exposure=self.c.max_correlated_exposure,
            symbol=symbol, positions=self.position_notionals(),
            correlations=self.correlations)
        out["caps_applied"] = sized["caps_applied"]
        out["reasons"].extend(sized["reasons"])
        if sized["blocked"] or sized["qty"] <= 0:
            out["veto_reason"] = sized["reasons"][-1] if sized["reasons"] else "sizing blocked"
            out["reasons"].append(f"veto: {out['veto_reason']}")
            return out
        qty = sized["qty"]
        if intended_qty is not None and intended_qty > 0 and intended_qty < qty:
            out["caps_applied"].append(
                f"arbiter intended size: {qty:.4f} -> {intended_qty:.4f}")
            qty = intended_qty
        out["approved"] = True
        out["qty"] = round(qty, 6)
        out["notional"] = round(qty * price, 2)
        return out

    # ------------------------------------------------------------ persistence
    def risk_state_dict(self) -> dict:
        """All risk state that must survive a restart (v2)."""
        return {"equity": self.last_equity, "day_start": self.day_start,
                "halted": self.halted, "reason": self.reason,
                "positions": self.positions, "error_count": self.error_count,
                "correlations": self.correlations.to_dict(),
                "halt_history": self.halt_history[-10:]}

    def restore_risk_state(self, d: dict) -> None:
        """Restore from ``risk_state_dict`` (v2) or a v1 payload (base
        fields only — new fields take their defaults). Never raises on
        a partial payload: a corrupt row starts fresh, it does not crash
        the risk engine."""
        try:
            self.last_equity = float(d.get("equity", self.last_equity))
            self.day_start = float(d.get("day_start", self.day_start))
            self.halted = bool(d.get("halted", False))
            self.reason = str(d.get("reason") or "")
            self.positions = {str(k): dict(v) for k, v in
                              (d.get("positions") or {}).items()}
            self.error_count = int(d.get("error_count") or 0)
            if d.get("correlations"):
                self.correlations = CorrelationMatrix.from_dict(d["correlations"])
            hist = d.get("halt_history") or []
            self.halt_history = [dict(e) for e in hist][-50:]
            self._event_seq = max([e.get("seq", 0) for e in self.halt_history],
                                  default=0)
            if self.halted and not self.reason:
                self.reason = "halted (restored)"
        except (ValueError, TypeError, AttributeError, KeyError):
            # Partial/corrupt row: keep the fresh defaults.
            pass
