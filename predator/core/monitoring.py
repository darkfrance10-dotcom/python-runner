"""Continuous calibration monitoring for the Stage 3 prediction engine
(Part 7: "probability calibration + continuous monitoring of prediction
quality").

One ``CalibrationMonitor`` per (symbol, horizon) head. It consumes the
matured labels drained from the head's LPI and tracks, on a rolling window:

- Brier score of the calibrated probabilities vs a naive baseline (the
  window's empirical base rate) and the Brier SKILL (1 - brier/brier_base).
- Reliability buckets: 10 bins over the calibrated probability, each with
  (n, mean predicted p, observed rate) — a calibrated head has mean_p ~
  observed rate in every populated bin.
- Rolling skill with OVERLAP-ADJUSTED effective n, exactly as the v1
  confidence gate does (audit §5.1): forecasts are made every tick while
  the horizon is ``h`` ticks, so only n / h of the resolved labels are
  independent. Using raw n would massively overstate the evidence.
- A paired t-statistic of (baseline Brier - model Brier) per label, with
  the same effective n.

DEMOTION (automatic, logged, never silent): when the rolling skill falls
below ``demote_skill`` (default -0.02 — the head is actively worse than
predicting the base rate) with at least ``min_n_eff`` effective samples,
the head is demoted to observe-only: the engine keeps learning and keeps
scoring it, but its predictions are flagged non-tradeable. Re-promotion
needs skill above ``repromote_skill`` (default +0.02 — deliberately far
from the demote threshold: with a +0.005 re-promote the head flapped
demote/re-promote every few hundred labels on noise, measured in the
Stage 3 canonical run; the 0.04 hysteresis gap stops the flapping).
Every transition is appended to ``events`` (and logged), so a demotion is
always visible in the record.

MULTIPLE TESTING (audit F-10): four horizons are four chances to pass a
gate at t >= 2. ``holm_trusted`` applies a Holm-Bonferroni correction
across heads: a head is trusted only if its paired t-test p-value passes
the Holm threshold for its rank. Without this the family-wise
false-positive rate is materially above the nominal level.
"""
import logging
import math
from collections import deque

log = logging.getLogger("predator.core.monitoring")


def _norm_sf(t):
    """Survival function of the standard normal (no scipy dependency)."""
    return 0.5 * math.erfc(t / math.sqrt(2.0))


class CalibrationMonitor:
    def __init__(self, horizon, window=1000, demote_skill=-0.02,
                 repromote_skill=0.02, min_n_eff=20):
        self.horizon = int(horizon)
        self.window = window
        self.demote_skill, self.repromote_skill = demote_skill, repromote_skill
        self.min_n_eff = min_n_eff
        # (cal_p, y, regime) — calibrated p only for SCORING; the Platt
        # calibrator itself still trains on raw outputs (core/calibration.py).
        self.buf = deque(maxlen=window)
        self.status = "live"  # "live" | "observe_only"
        self.events = []  # {"kind": "demoted"|"repromoted", "n":, "n_eff":, "skill":}
        self.n_total = 0
        self._last_transition_n = 0  # cooldown: no re-transition within 500 labels
        self._trust_cache = None  # (n_total, bool) — trusted() is O(window)
        # Stage 8 — forced observe-only (feed down / stale data): set by
        # the QUANT agent from RADAR's per-feed ``data_ok``. While forced,
        # the head is observe-only regardless of skill, and the automatic
        # re-promotion path is suspended (a head must never be re-promoted
        # on stale data). Cleared explicitly when the feed recovers.
        self.forced_observe_only = False
        self.force_reason = ""

    # ------------------------------------------------------------ forced demotion (Stage 8)
    def force_observe_only(self, reason: str = "feed down") -> None:
        """Force this head observe-only (feed down / stale data). Goes
        through the same ``status`` the skill demotion uses, so the
        prediction's ``status`` field and ``tradeable()`` see it with no
        second gate. Idempotent; every transition is recorded."""
        if self.forced_observe_only:
            return
        self.forced_observe_only = True
        self.force_reason = str(reason)
        self.status = "observe_only"
        ev = {"kind": "forced_observe_only", "n": self.n,
              "n_eff": round(self.n_eff, 1), "reason": self.force_reason}
        self.events.append(ev)
        log.warning("calibration forced observe-only h=%s (%s)",
                    self.horizon, self.force_reason)

    def clear_forced_observe_only(self) -> None:
        """Feed recovered: lift the forced demotion. The head returns to
        ``live`` status (its skill-based verdict still applies — a head
        with genuinely bad skill is re-demoted by ``_maybe_transition``
        at the next 100-label check, and ``trusted()`` still gates)."""
        if not self.forced_observe_only:
            return
        self.forced_observe_only = False
        self.force_reason = ""
        self.status = "live"
        self.events.append({"kind": "forced_cleared", "n": self.n,
                            "n_eff": round(self.n_eff, 1)})
        log.warning("calibration forced observe-only cleared h=%s",
                    self.horizon)

    # ------------------------------------------------------------ ingestion
    def observe(self, raw_p, cal_p, y, regime="UNKNOWN"):
        self.buf.append((float(cal_p), float(y), regime))
        self.n_total += 1
        # The transition check scans the whole rolling window — O(window).
        # Long-horizon windows hold up to 30*horizon labels (108k at
        # h=3600), so check at most every 100 labels, not every tick.
        if self.n_total % 100 == 0:
            self._maybe_transition()

    def observe_many(self, rows, regime="UNKNOWN"):
        for raw_p, cal_p, y, *_ in rows:
            self.observe(raw_p, cal_p, y, regime=regime)

    # ------------------------------------------------------------ metrics
    @property
    def n(self):
        return len(self.buf)

    @property
    def n_eff(self):
        """Overlap-adjusted effective sample size (v1 gate arithmetic)."""
        overlap = max(1.0, float(self.horizon))
        return self.n / overlap

    def brier_skill(self):
        """(brier_cal, brier_base, skill) on the rolling window, or None."""
        if self.n < 30:
            return None
        ybar = sum(y for _, y, _ in self.buf) / self.n
        br = sum((p - y) ** 2 for p, y, _ in self.buf) / self.n
        br_base = sum((ybar - y) ** 2 for _, y, _ in self.buf) / self.n
        if br_base <= 0:
            return (br, br_base, 0.0)
        return (br, br_base, 1.0 - br / br_base)

    def reliability_buckets(self, n_bins=10):
        """[(bin_lo, bin_hi, n, mean_p, obs_rate)] — empty bins omitted."""
        buckets = [[] for _ in range(n_bins)]
        for p, y, _ in self.buf:
            buckets[min(n_bins - 1, int(p * n_bins))].append((p, y))
        out = []
        for i, b in enumerate(buckets):
            if not b:
                continue
            out.append((i / n_bins, (i + 1) / n_bins, len(b),
                        sum(p for p, _ in b) / len(b),
                        sum(y for _, y in b) / len(b)))
        return out

    def significance(self):
        """Paired t-stat of (baseline Brier - model Brier) per label, with
        overlap-adjusted n_eff; returns (t, n_eff, p_value)."""
        if self.n < 30:
            return (0.0, self.n_eff, 1.0)
        ybar = sum(y for _, y, _ in self.buf) / self.n
        diffs = [(ybar - y) ** 2 - (p - y) ** 2 for p, y, _ in self.buf]
        mu = sum(diffs) / len(diffs)
        sd = math.sqrt(sum((x - mu) ** 2 for x in diffs) / (len(diffs) - 1)) or 1e-12
        t = mu / (sd / math.sqrt(max(self.n_eff, 1e-9)))
        return (t, self.n_eff, _norm_sf(t))

    def skill_by_regime(self):
        """{regime: (n, skill)} — regime-conditional calibration (Stage 3:
        the regime feeds the prediction engine as context, and its
        calibration is tracked per regime, not just globally)."""
        by_reg = {}
        for p, y, r in self.buf:
            by_reg.setdefault(r, []).append((p, y))
        out = {}
        for r, rows in by_reg.items():
            if len(rows) < 30:
                out[r] = (len(rows), None)
                continue
            ybar = sum(y for _, y in rows) / len(rows)
            br = sum((p - y) ** 2 for p, y in rows) / len(rows)
            br_base = sum((ybar - y) ** 2 for _, y in rows) / len(rows)
            out[r] = (len(rows), 1.0 - br / br_base if br_base > 0 else 0.0)
        return out

    # ------------------------------------------------------------ demotion
    def demote(self, reason: str = "") -> bool:
        """Explicit demotion to observe-only through the ONE demotion
        mechanism (same status field, same events list as the automatic
        skill demotion in ``_maybe_transition``). Idempotent: demoting
        an already observe-only head is a no-op returning False.
        Stage 9: the loss-feedback path calls this when a head's
        realized loss rate persistently exceeds its stated probability
        — the evidence travels in the event, and re-promotion stays
        the existing skill-based hysteresis path (never a second,
        silent mechanism)."""
        if self.status == "observe_only":
            return False
        self.status = "observe_only"
        self._last_transition_n = self.n_total
        ev = {"kind": "demoted", "n": self.n,
              "n_eff": round(self.n_eff, 1),
              "skill": (round(self.brier_skill()[2], 4)
                        if self.brier_skill() is not None else None),
              "reason": str(reason)}
        self.events.append(ev)
        log.warning("calibration demoted h=%s (%s)", self.horizon,
                    reason or "skill below threshold")
        return True

    def _maybe_transition(self):
        bs = self.brier_skill()
        if bs is None or self.n_eff < self.min_n_eff:
            return
        # Cooldown: overlapping labels make the rolling skill noisy, and
        # without a cooldown the head flaps demote/re-promote every few
        # hundred labels (measured in the Stage 3 canonical run: skill
        # swung -0.18 -> +0.16 between 100-label checks). A transition is
        # a safety event, not a tick-by-tick opinion.
        if self.n_total - self._last_transition_n < 500:
            return
        skill = bs[2]
        if self.status == "live" and skill < self.demote_skill:
            self.demote(f"rolling skill {skill:.4f} < {self.demote_skill}")
        elif (self.status == "observe_only" and not self.forced_observe_only
                and skill > self.repromote_skill):
            self.status = "live"
            self._last_transition_n = self.n_total
            ev = {"kind": "repromoted", "n": self.n, "n_eff": round(self.n_eff, 1),
                  "skill": round(skill, 4)}
            self.events.append(ev)
            log.warning("calibration re-promoted h=%s skill=%.4f n_eff=%.1f",
                        self.horizon, skill, self.n_eff)

    def trusted(self, min_skill=0.005, min_t=2.0):
        """The v1 trust gate, per head: rolling skill above ``min_skill``
        with a paired t-stat above ``min_t`` on at least ``min_n_eff``
        effective samples. Default is UNTRUSTED until proven — a long
        horizon simply cannot be judged yet (n_eff < min_n_eff), so its
        predictions stay observe-only even though nothing demoted it.
        (Stage 3 finding: without this, the multi_hour head was "live" with
        skill_cal -0.047 in the canonical run — live by default is wrong.)
        The verdict is cached and recomputed at most every 100 labels:
        the underlying scan is O(window) and _build runs every tick.
        """
        if (self._trust_cache is not None
                and self.n_total - self._trust_cache[0] < 100):
            return self._trust_cache[1]
        bs = self.brier_skill()
        ok = False
        if bs is not None and self.n_eff >= self.min_n_eff:
            t, _, _ = self.significance()
            ok = bs[2] > min_skill and t >= min_t
        self._trust_cache = (self.n_total, ok)
        return ok

    def summary(self):
        bs = self.brier_skill()
        t, n_eff, p = self.significance()
        return {"horizon": self.horizon, "n": self.n, "n_total": self.n_total,
                "n_eff": round(n_eff, 1), "status": self.status,
                "trusted": self.trusted(),
                "brier_cal": round(bs[0], 4) if bs else None,
                "brier_base": round(bs[1], 4) if bs else None,
                "skill": round(bs[2], 4) if bs else None,
                "t_stat": round(t, 2), "p_value": round(p, 4),
                "demotions": sum(1 for e in self.events if e["kind"] == "demoted"),
                "skill_by_regime": {r: (n, None if s is None else round(s, 4))
                                    for r, (n, s) in self.skill_by_regime().items()}}

    # ------------------------------------------------------------ persistence
    def state_dict(self):
        return {"horizon": self.horizon, "window": self.window,
                "demote_skill": self.demote_skill,
                "repromote_skill": self.repromote_skill,
                "min_n_eff": self.min_n_eff, "status": self.status,
                "n_total": self.n_total,
                "forced_observe_only": self.forced_observe_only,
                "force_reason": self.force_reason,
                "buf": [[p, y, r] for p, y, r in self.buf],
                "events": list(self.events),
                # The cached trust verdict is persisted too: without it a
                # reloaded monitor recomputes the verdict immediately while
                # the saved one still serves its cached value, and the two
                # engines' prediction STATUS diverges on the first
                # post-restart tick (caught by the round-trip test).
                "trust_cache": (list(self._trust_cache)
                                if self._trust_cache is not None else None),
                "last_transition_n": self._last_transition_n}

    @classmethod
    def from_state(cls, d):
        obj = cls(horizon=d["horizon"], window=d.get("window", 1000),
                  demote_skill=d.get("demote_skill", -0.02),
                  repromote_skill=d.get("repromote_skill", 0.02),
                  min_n_eff=d.get("min_n_eff", 20))
        obj.status = d.get("status", "live")
        obj.forced_observe_only = bool(d.get("forced_observe_only", False))
        obj.force_reason = str(d.get("force_reason", ""))
        # A forced demotion is restored as forced: a restart must not
        # silently re-promote a head that was observe-only because its
        # feed was down (the feed is still down until a fresh healthy
        # feed-health message arrives).
        if obj.forced_observe_only:
            obj.status = "observe_only"
        obj.n_total = d.get("n_total", len(d.get("buf", [])))
        obj.buf = deque([(float(p), float(y), r) for p, y, r in d.get("buf", [])],
                        maxlen=obj.window)
        obj.events = list(d.get("events", []))
        tc = d.get("trust_cache")
        obj._trust_cache = (tc[0], bool(tc[1])) if tc is not None else None
        obj._last_transition_n = d.get("last_transition_n", 0)
        return obj


def holm_trusted(monitors, alpha=0.05):
    """Holm-Bonferroni across heads (audit F-10): returns a list of bools
    aligned with ``monitors`` (one entry per head, in input order).

    Each monitor contributes its paired t-test p-value; p-values are sorted
    and tested against alpha/(m - rank). A head is trusted only if it and
    every smaller p-value pass. With one head this reduces to p < alpha.
    (Keyed by horizon would collide when two heads share a horizon — e.g.
    two symbols — so the result is positional, not a dict.)
    """
    scored = []
    for idx, m in enumerate(monitors):
        _, _, p = m.significance()
        scored.append((p, idx))
    scored.sort()
    out = [False] * len(monitors)
    m_n = len(scored)
    passed = True
    for rank, (p, idx) in enumerate(scored):
        ok = passed and p < alpha / max(1, m_n - rank)
        out[idx] = bool(ok)
        if not ok:
            passed = False
    return out
