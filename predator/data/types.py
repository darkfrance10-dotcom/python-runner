"""Typed market-data events for the v2 data layer (Part 6 / Part 15).

Every event carries:
- ``exchange`` / ``symbol`` — source identity (e.g. "okx" / "BTCUSDT").
- ``ts`` — EXCHANGE timestamp, seconds (float). The single clock for ordering
  and replay; never wall clock (audit F-14: mixed clocks).
- ``ingest_ts`` — local wall time at receipt, seconds. Recorded explicitly so
  the two clocks are never confused.
- ``seq`` — exchange sequence number where the venue provides one
  (OKX seqId/prevSeqId, Bybit orderbook seq, Binance lastUpdateId);
  ``None`` when the venue has no sequence for this message kind.

All types are frozen dataclasses with ``to_dict`` / ``from_dict`` so the raw
store and deterministic replay share one serialization. Gaps are NEVER filled
with invented data: a missing sequence is logged and flagged by the stream
manager, and the gap is visible in the recorded file (see ``stream.py``).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

# (price, qty) book levels, best first.
Level = tuple[float, float]


def _levels(raw) -> list[Level]:
    return [(float(p), float(q)) for p, q in raw]


@dataclass(frozen=True)
class Trade:
    exchange: str
    symbol: str
    ts: float
    ingest_ts: float
    price: float
    qty: float
    aggressor_sell: bool  # True when the aggressor sold (buyer was maker)
    trade_id: str = ""
    seq: Optional[int] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["type"] = "trade"
        return d

    @staticmethod
    def from_dict(d: dict) -> "Trade":
        d = {k: v for k, v in d.items() if k != "type"}
        return Trade(**d)


@dataclass(frozen=True)
class BookUpdate:
    exchange: str
    symbol: str
    ts: float
    ingest_ts: float
    bids: list[Level]
    asks: list[Level]
    is_snapshot: bool = False
    seq: Optional[int] = None
    prev_seq: Optional[int] = None  # OKX prevSeqId; None when the venue lacks it

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bids"] = [list(l) for l in self.bids]
        d["asks"] = [list(l) for l in self.asks]
        d["type"] = "book"
        return d

    @staticmethod
    def from_dict(d: dict) -> "BookUpdate":
        d = {k: v for k, v in d.items() if k != "type"}
        d["bids"] = _levels(d["bids"])
        d["asks"] = _levels(d["asks"])
        return BookUpdate(**d)


@dataclass(frozen=True)
class Funding:
    exchange: str
    symbol: str
    ts: float
    ingest_ts: float
    rate: float
    next_funding_ts: Optional[float] = None
    mark_price: Optional[float] = None
    seq: Optional[int] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["type"] = "funding"
        return d

    @staticmethod
    def from_dict(d: dict) -> "Funding":
        d = {k: v for k, v in d.items() if k != "type"}
        return Funding(**d)


@dataclass(frozen=True)
class OpenInterest:
    exchange: str
    symbol: str
    ts: float
    ingest_ts: float
    oi: float  # open interest in contracts (base units)
    seq: Optional[int] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["type"] = "oi"
        return d

    @staticmethod
    def from_dict(d: dict) -> "OpenInterest":
        d = {k: v for k, v in d.items() if k != "type"}
        return OpenInterest(**d)


@dataclass(frozen=True)
class MarkPrice:
    exchange: str
    symbol: str
    ts: float
    ingest_ts: float
    mark: float
    index: Optional[float] = None
    seq: Optional[int] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["type"] = "mark"
        return d

    @staticmethod
    def from_dict(d: dict) -> "MarkPrice":
        d = {k: v for k, v in d.items() if k != "type"}
        return MarkPrice(**d)


@dataclass(frozen=True)
class Liquidation:
    exchange: str
    symbol: str
    ts: float
    ingest_ts: float
    side: str  # side of the liquidated position: "long" | "short"
    price: float
    qty: float
    seq: Optional[int] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["type"] = "liq"
        return d

    @staticmethod
    def from_dict(d: dict) -> "Liquidation":
        d = {k: v for k, v in d.items() if k != "type"}
        return Liquidation(**d)


@dataclass(frozen=True)
class Kline:
    exchange: str
    symbol: str
    ts: float  # candle open time, seconds
    ingest_ts: float
    interval: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    end_ts: Optional[float] = None
    seq: Optional[int] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["type"] = "kline"
        return d

    @staticmethod
    def from_dict(d: dict) -> "Kline":
        d = {k: v for k, v in d.items() if k != "type"}
        return Kline(**d)


# Registry for the raw store / replay: "type" tag -> class.
_EVENT_TYPES = {
    "trade": Trade,
    "book": BookUpdate,
    "funding": Funding,
    "oi": OpenInterest,
    "mark": MarkPrice,
    "liq": Liquidation,
    "kline": Kline,
}

# Fields every event shares (used by the store/replay for fast peeking).
_COMMON_FIELDS = ("exchange", "symbol", "ts", "ingest_ts")


def event_to_json(ev) -> str:
    """Serialize any typed event to one JSON line (no spaces, stable order)."""
    return json.dumps(ev.to_dict(), separators=(",", ":"))


def event_from_dict(d: dict):
    """Rebuild a typed event from a dict (raises KeyError/ValueError on bad data)."""
    cls = _EVENT_TYPES[d["type"]]
    return cls.from_dict(d)


def event_from_json(line: str):
    return event_from_dict(json.loads(line))
