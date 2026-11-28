"""Stage 4 — MEMORY agent (Part 4).

Historical market configurations, pattern retrieval, outcome analysis.
SQLite-backed (its own tables in a sqlite file under ``state/predator/``
by default — ``memory.db``; the Stage 1 state store holds versioned model
state, MEMORY holds raw historical rows, so it gets its own database
file rather than a state-store row).

- ``store``: every snapshot contributes a feature-vector row
  ``[ret_1tick, imbalance, flow_norm]`` + the mid at that ts, with the
  outcome left NULL until it matures.
- ``resolve``: once ``ts_now - ts >= horizon_ticks``, the outcome is set
  (1 if the mid rose, else 0) — labels come only from later prices, never
  from the future at store time.
- ``recall``: k nearest stored configs (Euclidean distance on the feature
  vector) WITH a resolved outcome; the base rate is the fraction of those
  neighbours that went up. No neighbours → ``base_rate`` is None (unknown,
  not 0.5 — inventing a neutral base rate would be false precision).

Works on synthetic/recorded data now; real patterns accumulate once
recordings exist (Stage 8). Retrieval is a linear scan — fine at the
thousands-of-rows scale of this stage; an index is Stage 10 work if the
table grows past ~100k rows (documented, not silently slow).
"""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

from .base import Agent
from .messages import TOPIC_MEMORY, TOPIC_SNAPSHOT

from data.store import repo_root

DEFAULT_DB = repo_root() / "state" / "predator" / "memory.db"


class MemoryStore:
    def __init__(self, db_path=None):
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS snapshots ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " symbol TEXT NOT NULL, ts REAL NOT NULL,"
            " features TEXT NOT NULL, mid REAL NOT NULL,"
            " horizon_ticks INTEGER NOT NULL, outcome REAL)")

    def store(self, symbol: str, ts: float, features: list[float],
              mid: float, horizon_ticks: int = 30) -> int:
        cur = self._conn.execute(
            "INSERT INTO snapshots (symbol, ts, features, mid, horizon_ticks, outcome)"
            " VALUES (?, ?, ?, ?, ?, NULL)",
            (symbol, ts, json.dumps([float(x) for x in features]), float(mid),
             int(horizon_ticks)))
        self._conn.commit()
        return cur.lastrowid

    def resolve(self, symbol: str, ts_now: float, mid_now: float) -> int:
        """Set outcomes for rows whose horizon has matured. Returns the
        number of rows resolved by this call."""
        rows = self._conn.execute(
            "SELECT id, ts, mid, horizon_ticks FROM snapshots WHERE symbol=? AND outcome IS NULL",
            (symbol,)).fetchall()
        n = 0
        for row_id, ts, mid, horizon_ticks in rows:
            if ts_now - ts >= horizon_ticks:  # horizon in ticks; tick == 1 s on this path
                self._conn.execute(
                    "UPDATE snapshots SET outcome=? WHERE id=?",
                    (1.0 if mid_now > mid else 0.0, row_id))
                n += 1
        if n:
            self._conn.commit()
        return n

    def recall(self, features: list[float], k: int = 20,
               symbol: str | None = None):
        """(neighbours, base_rate): k nearest resolved configs and the
        fraction of them that went up. ``base_rate`` is None when there is
        nothing to recall from — unknown, not 0.5."""
        rows = self._conn.execute(
            "SELECT features, outcome FROM snapshots WHERE outcome IS NOT NULL"
            + (" AND symbol=?" if symbol else ""),
            ((symbol,) if symbol else ())).fetchall()
        scored = []
        for feat_json, outcome in rows:
            vec = json.loads(feat_json)
            if len(vec) != len(features):
                continue
            d = math.sqrt(sum((a - b) ** 2 for a, b in zip(vec, features)))
            scored.append((d, float(outcome)))
        scored.sort(key=lambda t: t[0])
        neighbours = scored[:k]
        if not neighbours:
            return [], None
        base_rate = sum(o for _, o in neighbours) / len(neighbours)
        return neighbours, base_rate

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]

    def close(self) -> None:
        self._conn.close()


class MemoryAgent(Agent):
    name = "memory"
    topics = (TOPIC_SNAPSHOT,)

    def __init__(self, bus=None, db_path=None, k: int = 20,
                 horizon_ticks: int = 30, timeout_s: float = 5.0):
        super().__init__(bus, timeout_s=timeout_s)
        self.store = MemoryStore(db_path)
        self.k = k
        self.horizon_ticks = horizon_ticks
        self._prev_mid: dict[str, float] = {}
        self.last_recall: dict | None = None

    def features_from_snapshot(self, p: dict) -> list[float]:
        symbol = p["symbol"]
        prev = self._prev_mid.get(symbol, p["mid"])
        ret = math.log(p["mid"] / prev) if prev and p["mid"] > 0 else 0.0
        self._prev_mid[symbol] = p["mid"]
        bids = sum(q for _, q in p["bids"])
        asks = sum(q for _, q in p["asks"])
        imb = (bids - asks) / (bids + asks) if (bids + asks) > 0 else 0.0
        tot = float(p["buy_vol"]) + float(p["sell_vol"])
        flow_norm = ((float(p["buy_vol"]) - float(p["sell_vol"])) / tot
                     if tot > 0 else 0.0)
        return [ret, imb, flow_norm]

    async def on_message(self, msg) -> None:
        if msg.topic != TOPIC_SNAPSHOT:
            return
        p = msg.payload
        symbol, ts = p["symbol"], float(p["ts"])
        feats = self.features_from_snapshot(p)
        self.store.resolve(symbol, ts, p["mid"])
        self.store.store(symbol, ts, feats, p["mid"],
                         horizon_ticks=self.horizon_ticks)
        neighbours, base_rate = self.store.recall(feats, k=self.k, symbol=symbol)
        payload = {"symbol": symbol, "ts": ts, "features": feats,
                   "n_neighbours": len(neighbours),
                   "base_rate": base_rate,
                   "k": self.k}
        self.last_recall = payload
        self.last_tick_ts = ts
        self.emit(TOPIC_MEMORY, payload, ts=ts,
                  correlation_id=msg.correlation_id)

    def close(self) -> None:
        self.store.close()
