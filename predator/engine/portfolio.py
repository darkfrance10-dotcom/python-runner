"""Spot, long-only simulated portfolio. State is rebuilt by replaying persisted fills (restart-safe, idempotent)."""
import sqlite3, time
from dataclasses import dataclass


@dataclass(frozen=True)
class Fill:
    fill_id: str
    order_id: str
    symbol: str
    side: str          # buy | sell
    qty: float
    price: float
    fee: float
    slippage_cost: float
    liquidity: str     # taker | maker
    ts: float


class Portfolio:
    def __init__(self, initial_capital: float, db_path: str = ":memory:"):
        self.initial = initial_capital
        self.db = sqlite3.connect(db_path)
        self.db.execute("""CREATE TABLE IF NOT EXISTS fills(fill_id TEXT PRIMARY KEY, order_id TEXT, symbol TEXT,
            side TEXT, qty REAL, price REAL, fee REAL, slip REAL, liq TEXT, ts REAL)""")
        self._reset()
        for r in self.db.execute("SELECT * FROM fills ORDER BY ts, rowid").fetchall():
            self._apply(Fill(*r))

    def _reset(self):
        self.cash = self.initial
        self.pos = {}            # symbol -> [qty, cost_basis_per_unit (fees included)]
        self.fills = []
        self.fees = self.slippage = self.realized = 0.0
        self.closed_pnls = []    # net P&L per closing fill
        self.peak = self.initial
        self.max_dd = 0.0
        self.day_start_equity = self.initial
        self.day = time.strftime("%Y-%m-%d", time.gmtime())
        self._seen = set()

    def apply_fill(self, f: Fill) -> bool:
        if f.fill_id in self._seen:
            return False  # duplicate protection
        self._validate(f)
        self.db.execute("INSERT INTO fills VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (f.fill_id, f.order_id, f.symbol, f.side, f.qty, f.price, f.fee, f.slippage_cost, f.liquidity, f.ts))
        self.db.commit()
        self._apply(f)
        return True

    def _validate(self, f):
        if f.side == "buy" and f.qty * f.price + f.fee > self.cash + 1e-9:
            raise ValueError("insufficient simulated cash")
        if f.side == "sell" and f.qty > self.pos.get(f.symbol, [0, 0])[0] + 1e-12:
            raise ValueError("insufficient simulated position (no shorting in spot mode)")

    def _apply(self, f: Fill):
        self._seen.add(f.fill_id)
        self.fills.append(f)
        self.fees += f.fee
        self.slippage += f.slippage_cost
        q, basis = self.pos.get(f.symbol, [0.0, 0.0])
        if f.side == "buy":
            self.cash -= f.qty * f.price + f.fee
            nq = q + f.qty
            self.pos[f.symbol] = [nq, (q * basis + f.qty * f.price + f.fee) / nq]
        else:
            self.cash += f.qty * f.price - f.fee
            pnl = f.qty * f.price - f.fee - f.qty * basis
            self.realized += pnl
            self.closed_pnls.append(pnl)
            nq = q - f.qty
            if nq < 1e-12:
                self.pos.pop(f.symbol, None)
            else:
                self.pos[f.symbol] = [nq, basis]

    def equity(self, marks: dict, now=None) -> float:
        eq = self.cash + sum(q * marks.get(s, b) for s, (q, b) in self.pos.items())
        self.peak = max(self.peak, eq)
        self.max_dd = max(self.max_dd, (self.peak - eq) / self.peak)
        today = time.strftime("%Y-%m-%d", time.gmtime(now if now is not None else time.time()))
        if today != self.day:
            self.day, self.day_start_equity = today, eq
        return eq

    def unrealized(self, marks):
        return sum(q * (marks.get(s, b) - b) for s, (q, b) in self.pos.items())

    def exposure(self, marks):
        return sum(q * marks.get(s, b) for s, (q, b) in self.pos.items())

    def stats(self):
        w = [p for p in self.closed_pnls if p > 0]
        l = [p for p in self.closed_pnls if p <= 0]
        gl = abs(sum(l))
        n = len(self.closed_pnls)
        return {
            "trades": n,
            "win_rate": len(w) / n if n else None,
            "profit_factor": (sum(w) / gl) if gl else None,
            "avg_win": sum(w) / len(w) if w else None,
            "avg_loss": sum(l) / len(l) if l else None,
            "expectancy": sum(self.closed_pnls) / n if n else None,
            "fees": self.fees, "slippage": self.slippage, "realized": self.realized,
        }
