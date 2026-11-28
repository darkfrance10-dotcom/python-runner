"""v2 exchange-independent data layer (Part 6).

- ``adapters/``: one adapter per exchange behind a common async interface.
- ``stream.py``: WS manager — reconnect, heartbeat, sequence validation,
  timestamp sync, duplicate/missing-event detection.
- ``store.py`` / ``replay.py``: raw event persistence + deterministic replay.
- ``feed.py``: DataLayer supervisor — starts safely with any subset of
  feeds (graceful degradation to spot-only, Part 18).
- ``state_store.py``: versioned learned-state store (Stage 2 foundation).
"""
from data.types import (BookUpdate, Funding, Kline, Liquidation, MarkPrice,
                       OpenInterest, Trade)

__all__ = ["BookUpdate", "Funding", "Kline", "Liquidation", "MarkPrice",
           "OpenInterest", "Trade"]
