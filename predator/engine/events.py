"""Single event type shared by live feed, recorder and replay, so live == backtest code path."""
import json
from dataclasses import dataclass


@dataclass
class Event:
    ts: float          # exchange/event time in seconds
    kind: str          # book | trade | funding | oi | liq
    symbol: str
    data: dict

    def to_json(self):
        return json.dumps({"ts": self.ts, "k": self.kind, "s": self.symbol, "d": self.data}, separators=(",", ":"))

    @staticmethod
    def from_json(line):
        j = json.loads(line)
        return Event(j["ts"], j["k"], j["s"], j["d"])
