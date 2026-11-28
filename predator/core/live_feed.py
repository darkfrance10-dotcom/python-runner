"""Bridge from the Stage 1 typed event layer to core Ticks (Stage 2).

The v0 core consumes one ``Tick`` per second: a top-of-book (bids/asks) plus
the aggressive buy/sell volume of that second. The Stage 1 data layer
produces typed events (``data.types``). This module converts them, per symbol:

- ``BookUpdate`` — latest book. Perps books (OKX / Bybit) are preferred; the
  Binance Vision spot book is the fallback when no perps book has arrived.
- ``Trade`` — aggressive buy/sell NOTIONAL (qty * price, USD) accumulated
  into 1-second buckets. Notional (not base qty) so BTC/ETH/SOL flows are
  comparable; the LPI z-scores make the rest scale-free.
- ``MarkPrice`` — latest perp mark, kept for a future spot/perp-divergence
  feature; it never fabricates a book.
- ``Funding`` / ``OpenInterest`` / ``Liquidation`` / ``Kline`` — NOT
  consumed by the v0/v1 core (book + trades only). They are counted in
  ``ignored_by_kind`` so the gap is visible, not silent. Stage 3 wired
  them into features through a SEPARATE feed (``core/perps.py``,
  ``PerpsFeed`` — perps state, not the Tick stream), so this module's
  contract is unchanged: it still counts them here.

Causality: a Tick for second ``s`` is emitted only once an event with
``ts >= s + 1`` has been seen (or ``flush`` is called), and emitted Ticks
are immutable — a later (even future-dated) event can never change one.
A late trade (``ts`` behind the current bucket) lands in the current
bucket instead of rewriting history. A second with no book produces no
Tick (never fabricate a book); a second with a book but no trades produces
a Tick with zero volumes.
"""
from collections import defaultdict

from .types import Tick

PERP_EXCHANGES = ("okx", "bybit")
SPOT_EXCHANGES = ("binance_vision", "binance")
IGNORED_KINDS = ("funding", "oi", "liq", "kline")


class _SymbolFeed:
    def __init__(self, symbol):
        self.symbol = symbol
        self.perp_book = None   # (bids, asks) tuples, best first
        self.spot_book = None
        self.bucket = None      # int second currently accumulating
        self.buy = 0.0
        self.sell = 0.0
        self.last_emitted = None
        self.n_ticks = 0
        self.n_dropped_no_book = 0

    def _book(self):
        return self.perp_book if self.perp_book is not None else self.spot_book

    def _emit(self, second):
        book = self._book()
        if book is None:
            self.n_dropped_no_book += 1
            return None
        bids, asks = book
        tick = Tick(ts=second, bids=tuple(bids), asks=tuple(asks),
                    buy_vol=self.buy, sell_vol=self.sell)
        self.n_ticks += 1
        self.last_emitted = second
        return tick

    def _roll_to(self, second):
        """Close buckets up to (excluding) ``second``; returns completed Ticks."""
        out = []
        if self.bucket is None:
            self.bucket = second
            return out
        while self.bucket < second:
            t = self._emit(self.bucket)
            if t is not None:
                out.append(t)
            self.bucket += 1
            self.buy = self.sell = 0.0
        return out

    def on_event(self, ev):
        kind = type(ev).__name__
        if kind == "BookUpdate":
            book = (tuple(ev.bids[:5]), tuple(ev.asks[:5]))
            if ev.exchange in PERP_EXCHANGES:
                self.perp_book = book
            elif ev.exchange in SPOT_EXCHANGES:
                self.spot_book = book
            else:
                self.perp_book = book
            return []
        if kind == "Trade":
            second = int(ev.ts)
            out = self._roll_to(second)
            self.buy += ev.qty * ev.price if not ev.aggressor_sell else 0.0
            self.sell += ev.qty * ev.price if ev.aggressor_sell else 0.0
            return out
        if kind == "MarkPrice":
            return []
        return []

    def flush(self, now):
        """Emit Ticks for all complete seconds before ``int(now)``."""
        return self._roll_to(int(now))


class LiveFeed:
    """Routes Stage 1 typed events to per-symbol Tick streams."""

    def __init__(self, symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT")):
        self.symbols = [s.upper() for s in symbols]
        self.feeds = {s: _SymbolFeed(s) for s in self.symbols}
        self.ignored_by_kind = defaultdict(int)
        self.n_events = 0

    def on_event(self, ev):
        """Feed one typed event; returns [(symbol, Tick), ...] completed by it."""
        self.n_events += 1
        kind = type(ev).__name__
        if kind in ("Funding", "OpenInterest", "Liquidation", "Kline"):
            self.ignored_by_kind[kind] += 1
            return []
        feed = self.feeds.get(ev.symbol.upper())
        if feed is None:
            return []
        if kind == "MarkPrice":
            self.ignored_by_kind["MarkPrice_kept_no_tick"] += 1
            return []
        return [(ev.symbol.upper(), t) for t in feed.on_event(ev)]

    def flush(self, now):
        """Emit all complete Ticks up to ``now`` for every symbol."""
        out = []
        for sym, feed in self.feeds.items():
            out.extend((sym, t) for t in feed.flush(now))
        return sorted(out, key=lambda st: (st[1].ts, st[0]))

    def stats(self):
        return {"events": self.n_events,
                "ignored_by_kind": dict(self.ignored_by_kind),
                "ticks": {s: f.n_ticks for s, f in self.feeds.items()},
                "dropped_no_book": {s: f.n_dropped_no_book
                                    for s, f in self.feeds.items()}}
