"""Stage 6 — Correlation exposure (Part 8).

SURVIVOR must limit exposure across CORRELATED symbols: a BTC long plus
an ETH long is not two independent bets. Two sources, in priority order:

1. MEASURED — ``CorrelationMatrix.from_returns`` computes Pearson
   correlations on aligned return series (e.g. from recorded data once
   the Stage 8 runtime has produced it). A pair is measured only with
   >= ``min_overlap`` overlapping observations; anything short of that
   falls back to the default for that pair and is listed in
   ``unmeasured_pairs``. No correlation is ever silently invented: the
   matrix carries its ``source`` string and ``measured`` flag, and
   ``to_dict`` persists both so a reload knows what it is trusting.

2. CONSERVATIVE DEFAULT — until measured data exists, every pair of
   distinct symbols among BTC/ETH/SOL is assumed correlated at 0.85.
   This is NOT a measured number: crypto majors are highly correlated
   in every published 2023-2025 estimate (typically 0.8-0.9 for
   BTC/ETH), and 0.85 sits at the conservative (high) end of that
   range, so the cap binds early rather than late. It is labelled
   ASSUMED everywhere it is used (``measured=False``,
   ``source="assumed default ..."``) and must be replaced by measured
   values from recorded data as soon as they exist (Stage 8/10).
   No real recorded data exists yet, so the default is the honest
   state of the system today.

``correlated_exposure`` is the exposure SURVIVOR charges against the
correlated-exposure cap: the new position's notional PLUS, for every
existing position, rho(new, existing) x its notional — but only for
POSITIVE rho. A negative correlation is ignored (treated as 0): it is
never allowed to offset risk, because a correlation that inverts in a
stress event would leave the book under-protected. That is a deliberate
conservative choice, documented here.
"""
from __future__ import annotations

import math

# Conservative assumed default correlation between any two distinct
# crypto majors (BTC/ETH/SOL). ASSUMED, not measured — see module docstring.
DEFAULT_PAIR_CORRELATION = 0.85

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")

DEFAULT_CORRELATIONS: dict[tuple[str, str], float] = {
    ("BTCUSDT", "ETHUSDT"): DEFAULT_PAIR_CORRELATION,
    ("BTCUSDT", "SOLUSDT"): DEFAULT_PAIR_CORRELATION,
    ("ETHUSDT", "SOLUSDT"): DEFAULT_PAIR_CORRELATION,
}

MIN_OVERLAP = 30  # observations needed before a pair counts as measured


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    """Pearson correlation, or None when it is undefined (too few points
    or zero variance on either side). Pure python — no numpy dependency
    for a function that runs a handful of times per decision."""
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0.0 or syy <= 0.0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    r = sxy / math.sqrt(sxx * syy)
    return max(-1.0, min(1.0, r))


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


class CorrelationMatrix:
    """Pairwise symbol correlations with provenance.

    ``get(a, b)`` returns 1.0 for a == b, the measured value when the
    pair was measured, else the conservative default. ``measured`` is
    True only when EVERY pair was measured; ``unmeasured_pairs`` lists
    the pairs still on the default.
    """

    def __init__(self, values: dict[tuple[str, str], float] | None = None,
                 measured_pairs: set[tuple[str, str]] | None = None,
                 source: str = "assumed default (0.85 all pairs, not measured)"):
        self.values: dict[tuple[str, str], float] = {}
        for (a, b), v in (values or {}).items():
            self.values[_pair_key(a, b)] = max(-1.0, min(1.0, float(v)))
        self.measured_pairs: set[tuple[str, str]] = {
            _pair_key(a, b) for a, b in (measured_pairs or set())}
        self.source = source

    # ------------------------------------------------------------ access
    def get(self, a: str, b: str) -> float:
        if a == b:
            return 1.0
        return self.values.get(_pair_key(a, b), DEFAULT_PAIR_CORRELATION)

    def is_measured(self, a: str, b: str) -> bool:
        return a == b or _pair_key(a, b) in self.measured_pairs

    @property
    def measured(self) -> bool:
        pairs = {_pair_key(a, b) for i, a in enumerate(SYMBOLS)
                 for b in SYMBOLS[i + 1:]}
        return pairs <= self.measured_pairs

    @property
    def unmeasured_pairs(self) -> list[tuple[str, str]]:
        pairs = [_pair_key(a, b) for i, a in enumerate(SYMBOLS)
                 for b in SYMBOLS[i + 1:]]
        return [p for p in pairs if p not in self.measured_pairs]

    # ------------------------------------------------------------ construction
    @classmethod
    def default(cls) -> "CorrelationMatrix":
        """The conservative assumed default (see module docstring)."""
        return cls(values=dict(DEFAULT_CORRELATIONS), measured_pairs=set())

    @classmethod
    def from_returns(cls, returns: dict[str, list[float]],
                     min_overlap: int = MIN_OVERLAP) -> "CorrelationMatrix":
        """Measure pairwise Pearson correlations from aligned return
        series (same index = same period). A pair counts as measured
        only with >= ``min_overlap`` overlapping observations and a
        defined Pearson value; every other pair falls back to the
        conservative default and is listed in ``unmeasured_pairs``."""
        values: dict[tuple[str, str], float] = {}
        measured: set[tuple[str, str]] = set()
        syms = sorted(returns)
        for i, a in enumerate(syms):
            for b in syms[i + 1:]:
                n = min(len(returns[a]), len(returns[b]))
                r = _pearson(returns[a][:n], returns[b][:n]) if n >= min_overlap else None
                if r is None:
                    values[_pair_key(a, b)] = DEFAULT_PAIR_CORRELATION
                else:
                    values[_pair_key(a, b)] = r
                    measured.add(_pair_key(a, b))
        n_obs = {s: len(v) for s, v in returns.items()}
        return cls(values=values, measured_pairs=measured,
                   source=(f"measured from returns {n_obs} "
                           f"(min overlap {min_overlap}); unmeasured pairs "
                           f"on assumed default {DEFAULT_PAIR_CORRELATION}"))

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {"values": {f"{a}|{b}": v for (a, b), v in self.values.items()},
                "measured_pairs": [f"{a}|{b}" for a, b in self.measured_pairs],
                "source": self.source}

    @classmethod
    def from_dict(cls, d: dict) -> "CorrelationMatrix":
        values = {}
        for k, v in (d.get("values") or {}).items():
            a, b = k.split("|")
            values[(a, b)] = float(v)
        measured = {tuple(k.split("|")) for k in (d.get("measured_pairs") or [])}
        return cls(values=values, measured_pairs=measured,
                   source=d.get("source") or "assumed default (0.85 all pairs, not measured)")


def correlated_exposure(new_symbol: str, new_notional: float,
                        positions: dict[str, float],
                        corr: CorrelationMatrix | None = None) -> float:
    """Exposure charged against the correlated-exposure cap for a new
    position of ``new_notional`` in ``new_symbol``.

    ``positions`` maps symbol -> existing notional (absolute value).
    Charged exposure = new notional + sum over existing positions of
    max(0, rho) x existing notional. Same-symbol exposure counts at
    rho = 1. Negative correlations are ignored (treated as 0) — see
    the module docstring for why.
    """
    corr = corr or CorrelationMatrix.default()
    total = float(new_notional)
    for sym, notional in positions.items():
        rho = corr.get(new_symbol, sym)
        if rho > 0:
            total += rho * abs(float(notional))
    return total
