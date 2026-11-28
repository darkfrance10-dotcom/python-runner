from dataclasses import dataclass, asdict
from typing import Optional
import time

@dataclass
class MarketState:
    symbol: str
    bid: float = 0.0
    ask: float = 0.0
    bid_qty: float = 0.0
    ask_qty: float = 0.0
    mid: float = 0.0
    last: float = 0.0
    event_time: float = 0.0
    book_time: float = 0.0
    book_valid: bool = False
    trades: list = None
    bids: list = None
    asks: list = None
    def __post_init__(self):
        self.trades = self.trades if self.trades is not None else []
        self.bids = self.bids if self.bids is not None else []
        self.asks = self.asks if self.asks is not None else []

@dataclass
class Signal:
    symbol: str
    action: str
    score: float
    probability_up: float
    probability_down: float
    expected_move: float
    stop: float
    target: float
    reason: str
    timestamp: float = 0.0
    features: dict = None
    def __post_init__(self):
        self.timestamp = self.timestamp or time.time()
        self.features = self.features or {}
    def to_dict(self): return asdict(self)

@dataclass
class Position:
    symbol: str
    side: str
    qty: float
    entry: float
    stop: float
    target: float
    entry_fee: float
    opened_at: float
    signal_score: float
    unrealized: float = 0.0
    def to_dict(self): return asdict(self)
