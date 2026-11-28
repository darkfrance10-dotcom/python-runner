"""Exchange adapters (one per venue, one common interface)."""
from data.adapters.base import AdapterUnavailable, ExchangeAdapter
from data.adapters.binance_vision import BinanceVisionAdapter
from data.adapters.bybit import BybitAdapter
from data.adapters.okx import OkxAdapter

__all__ = [
    "AdapterUnavailable",
    "ExchangeAdapter",
    "BinanceVisionAdapter",
    "BybitAdapter",
    "OkxAdapter",
]

# Default adapter set, in priority order: OKX = primary perps source
# (probe 28 Nov 2026: full REST+WS reachable), Bybit = WS-only secondary,
# Binance Vision = spot anchor.
DEFAULT_ADAPTERS = (OkxAdapter, BybitAdapter, BinanceVisionAdapter)
