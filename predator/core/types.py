from dataclasses import dataclass
from typing import List, Tuple

@dataclass(frozen=True)
class Tick:
    ts: int
    bids: Tuple[Tuple[float, float], ...]   # best first
    asks: Tuple[Tuple[float, float], ...]
    buy_vol: float    # aggressive buy volume in tick
    sell_vol: float

    @property
    def mid(self): return 0.5 * (self.bids[0][0] + self.asks[0][0])
