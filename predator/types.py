"""Normalized event constructors. Events are plain dicts (JSON-serializable, replayable).

Common keys: ts (float, seconds, exchange time where available), venue, symbol, kind.
kinds: trade, book, mark, oi, liq, gap (book desync / data loss notice).
"""
from __future__ import annotations


def trade(ts, venue, symbol, price, qty, aggressor, tid=None):
    return {"ts": ts, "venue": venue, "symbol": symbol, "kind": "trade", "price": float(price), "qty": float(qty),
            "side": aggressor, "id": tid}


def book(ts, venue, symbol, bids, asks):
    return {"ts": ts, "venue": venue, "symbol": symbol, "kind": "book", "bids": bids, "asks": asks}


def mark(ts, venue, symbol, mark_px=None, index_px=None, funding=None, next_funding_ts=None):
    return {"ts": ts, "venue": venue, "symbol": symbol, "kind": "mark", "mark": mark_px, "index": index_px,
            "funding": funding, "next_funding_ts": next_funding_ts}


def oi(ts, venue, symbol, value):
    return {"ts": ts, "venue": venue, "symbol": symbol, "kind": "oi", "oi": float(value)}


def liq(ts, venue, symbol, side, qty, price):
    return {"ts": ts, "venue": venue, "symbol": symbol, "kind": "liq", "side": side, "qty": float(qty), "price": float(price)}


def gap(ts, venue, symbol, reason):
    return {"ts": ts, "venue": venue, "symbol": symbol, "kind": "gap", "reason": reason}
