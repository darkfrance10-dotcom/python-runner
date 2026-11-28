"""Perps features for the Stage 3 prediction engine (Part 7 / Part 3).

Source: OKX is the perps source (Stage 1 probe: OKX REST+WS fully
reachable from US runners; Bybit WS-only). This module consumes the Stage 1
typed events (``data.types``) — Funding, OpenInterest, Liquidation,
MarkPrice, BookUpdate — and turns them into four z-scored features that the
multi-horizon LPI heads can append to their feature vector
(``LPI(use_perps=True)``). No live network anywhere here: unit tests use
canned typed events; the OOS evaluation uses the synthetic perps generator
in ``core/replay.py`` (``synthetic_with_perps``).

Features (all causal — an event only affects features at ts >= its own ts;
a feature with no data yet is 0.0 and reported unavailable, never faked):
  [0] funding_z  — z-score of the funding rate. Hypothesis: an extreme
                   funding rate means the perp is crowded one way; crowded
                   longs pay shorts, so dislocation precedes mean reversion
                   (or, when it keeps rising, continuation into a squeeze).
  [1] oi_chg     — z-score of the log OI change between consecutive OI
                   observations. Hypothesis: rising OI + price up = new
                   longs (continuation); rising OI + price down = new shorts;
                   falling OI = position closures (exhaustion).
  [2] liq_flow   — z-score of the signed liquidation notional in the current
                   second (long liquidations = forced selling, negative;
                   short liquidations = forced buying, positive).
                   Hypothesis: liquidation bursts cascade (forced selling
                   begets more selling) until exhaustion, then revert.
  [3] divergence — z-score of (mark - spot mid) / spot mid in bps (Vision
                   spot vs OKX mark). Hypothesis: a wide perp premium means
                   aggressive perp longs; convergence trades predict the
                   spot catching up or the perp coming back.

Keep/reject is decided OOS exactly like Stage 2 (margin > 0.01 over the
base heads on the same synthetic protocol); see ``core/ablation3.py`` and
AUDIT.md Stage 3. A feature group that does not clear the bar stays OFF
by default and its code is kept for a real-data re-test (Stage 10).
"""
import math
from collections import defaultdict

from .lpi import EWZ

FEATURE_NAMES = ["funding_z", "oi_chg", "liq_flow", "divergence"]


class PerpsState:
    """Per-symbol perps state: latest funding / OI / mark / spot mid plus
    the normalizers that turn them into z-scored features."""

    def __init__(self):
        # Prior variance scales (see EWZ v0): funding varies ~1e-3 around
        # a ~1e-4 level; OI log-changes ~2e-4; liquidation notionals ~tens
        # of USD in a second; divergence ~±8 bps. Without these priors the
        # scale-relative init underestimates the variance and early
        # z-scores explode (Stage 3 ablation finding).
        self.z_fund = EWZ(v0=1e-6)
        self.z_oi = EWZ(v0=4e-8)
        self.z_liq = EWZ(v0=900.0)
        self.z_div = EWZ(v0=64.0)
        self.funding_z = 0.0
        self.oi_chg = 0.0
        self.liq_z = 0.0
        self.div_z = 0.0
        self.seen = {"funding": False, "oi": False, "liq": False, "mark": False}
        self.last_funding = None
        self.last_oi = None
        self.last_mark = None
        self.last_spot_mid = None
        self._liq_buckets = defaultdict(float)  # int second -> signed notional
        self._cache_ts = None
        self._cache_vec = None

    # ------------------------------------------------------------ updates
    def on_funding(self, rate):
        self.last_funding = float(rate)
        self.funding_z = self.z_fund.z(float(rate))
        self.seen["funding"] = True
        self._cache_ts = None

    def on_oi(self, oi):
        oi = float(oi)
        if self.last_oi is not None and self.last_oi > 0 and oi > 0:
            self.oi_chg = self.z_oi.z(math.log(oi / self.last_oi))
        self.last_oi = oi
        self.seen["oi"] = True
        self._cache_ts = None

    def on_liquidation(self, side, qty, price, ts):
        """side = side of the liquidated position ('long'/'short')."""
        notional = float(qty) * float(price)
        signed = -notional if side == "long" else +notional
        self._liq_buckets[int(ts)] += signed
        self.seen["liq"] = True
        self._cache_ts = None

    def on_mark(self, mark, spot_mid=None):
        self.last_mark = float(mark)
        if spot_mid is not None:
            self.last_spot_mid = float(spot_mid)
        self.seen["mark"] = True
        self._update_div()
        self._cache_ts = None

    def on_spot_mid(self, mid):
        self.last_spot_mid = float(mid)
        self._update_div()
        self._cache_ts = None

    def _update_div(self):
        if self.last_mark is not None and self.last_spot_mid:
            div_bps = (self.last_mark - self.last_spot_mid) / self.last_spot_mid * 1e4
            self.div_z = self.z_div.z(div_bps)

    def update_from_dict(self, d, ts, spot_mid=None):
        """Synthetic-harness helper: d may carry funding / oi / mark /
        liq_long / liq_short (notionals). Missing keys are skipped."""
        if d.get("funding") is not None:
            self.on_funding(d["funding"])
        if d.get("oi") is not None:
            self.on_oi(d["oi"])
        if d.get("mark") is not None:
            self.on_mark(d["mark"], spot_mid)
        elif spot_mid is not None:
            self.on_spot_mid(spot_mid)
        if d.get("liq_long"):
            self.on_liquidation("long", d["liq_long"], 1.0, ts)
        if d.get("liq_short"):
            self.on_liquidation("short", d["liq_short"], 1.0, ts)

    # ------------------------------------------------------------ features
    @property
    def n_available(self):
        """How many of the 4 features have real data (0..4)."""
        return sum(1 for v in self.seen.values() if v)

    def features(self, ts):
        """[funding_z, oi_chg, liq_flow, divergence] for second ``ts``.

        Cached per ts: the four LPI heads share one PerpsState and must not
        advance its normalizers four times per tick. Components with no data
        yet are 0.0. The liquidation component is the z-score of the signed
        notional liquidated in THIS second (0.0 when none).
        """
        ts = int(ts)
        if self._cache_ts == ts and self._cache_vec is not None:
            return list(self._cache_vec)
        liq = self._liq_buckets.get(ts, 0.0)
        # Only advance the liq normalizer when this second actually had
        # liquidations; otherwise the feature is 0 and the normalizer is
        # untouched (a quiet second is not information about flow scale).
        self.liq_z = self.z_liq.z(liq) if liq else 0.0
        vec = [self.funding_z if self.seen["funding"] else 0.0,
               self.oi_chg if self.seen["oi"] else 0.0,
               self.liq_z if self.seen["liq"] else 0.0,
               self.div_z if self.seen["mark"] and self.last_spot_mid else 0.0]
        # Clip: a z-score beyond ±5 is already "extreme" and extra magnitude
        # is noise — an unclipped early z (before the EWMA variance adapts)
        # lets one tick dominate the logit (Stage 3 ablation finding).
        vec = [max(-5.0, min(5.0, v)) for v in vec]
        self._cache_ts, self._cache_vec = ts, list(vec)
        return list(vec)

    def liq_notional(self, ts):
        """Signed liquidation notional (USD) in second ``ts`` (long liq
        negative, short liq positive); 0.0 when none."""
        return float(self._liq_buckets.get(int(ts), 0.0))

    def divergence_bps(self):
        """(mark - spot mid) / spot mid in bps, or None when either leg
        is missing."""
        if self.last_mark is not None and self.last_spot_mid:
            return (self.last_mark - self.last_spot_mid) / self.last_spot_mid * 1e4
        return None

    # ------------------------------------------------------------ persistence
    def state_dict(self):
        # Liquidation buckets are persisted (pruned to the last 3600 s):
        # a bucket is only ever read at its own second, and seconds are
        # monotonic, so older buckets are dead — but a restart must reproduce
        # the CURRENT second's bucket exactly, or the first post-restart
        # features differ from the pre-restart ones (caught by the
        # round-trip test: 0.478 vs 0.485 on the first continuation tick).
        buckets = dict(self._liq_buckets)
        if buckets:
            cut = max(buckets) - 3600
            buckets = {k: v for k, v in buckets.items() if k > cut}
        return {"funding_z": self.funding_z, "oi_chg": self.oi_chg,
                "liq_z": self.liq_z, "div_z": self.div_z,
                "seen": dict(self.seen),
                "last_funding": self.last_funding, "last_oi": self.last_oi,
                "last_mark": self.last_mark,
                "last_spot_mid": self.last_spot_mid,
                "liq_buckets": [[k, v] for k, v in sorted(buckets.items())],
                "z_fund": self.z_fund.state_dict(),
                "z_oi": self.z_oi.state_dict(),
                "z_liq": self.z_liq.state_dict(),
                "z_div": self.z_div.state_dict()}

    @classmethod
    def from_state(cls, d):
        obj = cls()
        obj.funding_z, obj.oi_chg = d["funding_z"], d["oi_chg"]
        obj.liq_z, obj.div_z = d["liq_z"], d["div_z"]
        obj.seen = dict(d["seen"])
        obj.last_funding, obj.last_oi = d["last_funding"], d["last_oi"]
        obj.last_mark = d["last_mark"]
        obj.last_spot_mid = d["last_spot_mid"]
        obj._liq_buckets = defaultdict(
            float, {int(k): float(v) for k, v in d.get("liq_buckets", [])})
        obj.z_fund = EWZ.from_state(d["z_fund"])
        obj.z_oi = EWZ.from_state(d["z_oi"])
        obj.z_liq = EWZ.from_state(d["z_liq"])
        obj.z_div = EWZ.from_state(d["z_div"])
        return obj


class PerpsFeed:
    """Routes Stage 1 typed events to per-symbol PerpsState.

    Consumes Funding / OpenInterest / Liquidation / MarkPrice / BookUpdate
    (the last only for the spot-mid leg of the divergence feature). Trade /
    Kline events are counted as ignored (they belong to the Tick layer).
    This is deliberately separate from ``LiveFeed``: LiveFeed still counts
    perps kinds as ignored for the Tick stream (its Stage 2 contract), while
    this feed owns the perps feature state.
    """

    KINDS = ("Funding", "OpenInterest", "Liquidation", "MarkPrice", "BookUpdate")

    def __init__(self, symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT")):
        self.symbols = [s.upper() for s in symbols]
        self.states = {s: PerpsState() for s in self.symbols}
        self.counts = defaultdict(int)
        self.n_events = 0

    def state(self, symbol):
        return self.states.get(symbol.upper())

    def on_event(self, ev):
        kind = type(ev).__name__
        self.n_events += 1
        if kind not in self.KINDS:
            self.counts[f"ignored:{kind}"] += 1
            return False
        st = self.states.get(ev.symbol.upper())
        if st is None:
            return False
        self.counts[kind] += 1
        if kind == "Funding":
            st.on_funding(ev.rate)
        elif kind == "OpenInterest":
            st.on_oi(ev.oi)
        elif kind == "Liquidation":
            st.on_liquidation(ev.side, ev.qty, ev.price, ev.ts)
        elif kind == "MarkPrice":
            # Mark only: the spot leg of the divergence comes from a real
            # BookUpdate (Vision spot book), never from the index price.
            st.on_mark(ev.mark)
        elif kind == "BookUpdate":
            if ev.bids and ev.asks:
                st.on_spot_mid(0.5 * (ev.bids[0][0] + ev.asks[0][0]))
        return True

    def stats(self):
        return {"events": self.n_events, "counts": dict(self.counts),
                "available": {s: st.n_available for s, st in self.states.items()}}

    # ------------------------------------------------------------ persistence (Stage 8)
    def state_dict(self):
        return {"version": 1,
                "states": {s: st.state_dict() for s, st in self.states.items()},
                "counts": dict(self.counts), "n_events": self.n_events}

    @classmethod
    def from_state(cls, d, symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT")):
        obj = cls(symbols=symbols)
        for s, sd in (d.get("states") or {}).items():
            if s in obj.states:
                obj.states[s] = PerpsState.from_state(sd)
        obj.counts.update(d.get("counts", {}))
        obj.n_events = int(d.get("n_events", 0))
        return obj
