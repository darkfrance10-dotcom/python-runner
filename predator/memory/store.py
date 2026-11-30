"""Persistence (SQLite) with a background writer so the event loop never blocks, plus an in-memory similarity index.

Stores: observations, opportunities (incl. rejected + reasons), predictions/outcomes, trades, orders/fills
(execution quality), equity curve, regimes, agent performance, model versions, system events.
"""
from __future__ import annotations
import json, os, queue, sqlite3, threading, time
import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS observations(id INTEGER PRIMARY KEY, ts REAL, symbol TEXT, regime TEXT, mid REAL, features TEXT);
CREATE TABLE IF NOT EXISTS opportunities(id INTEGER PRIMARY KEY, ts REAL, symbol TEXT, tier TEXT, side TEXT, ev_bps REAL, ev_lcb_bps REAL, p_target REAL, p_stop REAL, oqi REAL, reasons TEXT, executed INTEGER, payload TEXT);
CREATE TABLE IF NOT EXISTS outcomes(id INTEGER PRIMARY KEY, ts REAL, symbol TEXT, regime TEXT, version INTEGER, p_up REAL, p_down REAL, p_flat REAL, confidence REAL, y INTEGER, age_s REAL, vec TEXT);
CREATE TABLE IF NOT EXISTS trades(id INTEGER PRIMARY KEY, ts_open REAL, ts_close REAL, symbol TEXT, side TEXT, qty REAL, entry REAL, exit REAL, gross REAL, fees REAL, funding REAL, slippage REAL, net REAL, reason TEXT, regime TEXT, oqi REAL, payload TEXT);
CREATE TABLE IF NOT EXISTS fills(id INTEGER PRIMARY KEY, ts REAL, symbol TEXT, side TEXT, qty REAL, px REAL, fee REAL, taker INTEGER, slip REAL, tag TEXT);
CREATE TABLE IF NOT EXISTS orders(id INTEGER PRIMARY KEY, ts REAL, oid INTEGER, symbol TEXT, side TEXT, otype TEXT, qty REAL, price REAL, status TEXT, filled REAL, reason TEXT, tag TEXT);
CREATE TABLE IF NOT EXISTS equity(id INTEGER PRIMARY KEY, ts REAL, equity REAL, cash REAL, unrealized REAL, drawdown REAL, daily_pnl REAL, exposure REAL);
CREATE TABLE IF NOT EXISTS agent_perf(id INTEGER PRIMARY KEY, ts REAL, agent TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS model_versions(id INTEGER PRIMARY KEY, ts REAL, symbol TEXT, event TEXT, version INTEGER, reason TEXT);
CREATE TABLE IF NOT EXISTS system_events(id INTEGER PRIMARY KEY, ts REAL, level TEXT, kind TEXT, message TEXT);
CREATE INDEX IF NOT EXISTS ix_opp_ts ON opportunities(ts); CREATE INDEX IF NOT EXISTS ix_eq_ts ON equity(ts); CREATE INDEX IF NOT EXISTS ix_tr_ts ON trades(ts_close);
"""
TABLES = {"observations", "opportunities", "outcomes", "trades", "fills", "orders", "equity", "agent_perf", "model_versions", "system_events"}


class Store:
    def __init__(self, path=":memory:", sync=None):
        self.path = path; self.sync = (path == ":memory:") if sync is None else sync
        if path != ":memory:": os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
        if path != ":memory:": self.conn.execute("PRAGMA journal_mode=WAL"); self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(SCHEMA); self.conn.commit()
        self.q = queue.Queue(maxsize=100000); self.lock = threading.Lock(); self.dropped = 0; self.stop = False; self.t = None
        if not self.sync: self.t = threading.Thread(target=self._writer, daemon=True); self.t.start()

    def put(self, table, row: dict):
        assert table in TABLES
        if self.sync: self._insert(table, row); return
        try: self.q.put_nowait((table, row))
        except queue.Full: self.dropped += 1

    def _insert(self, table, row):
        cols = ",".join(row); ph = ",".join("?" * len(row))
        vals = [json.dumps(v, default=str) if isinstance(v, (dict, list)) else v for v in row.values()]
        with self.lock: self.conn.execute(f"INSERT INTO {table}({cols}) VALUES({ph})", vals)

    def _writer(self):
        pending = 0; last = time.time()
        while not self.stop or not self.q.empty():
            try:
                table, row = self.q.get(timeout=0.5); self._insert(table, row); pending += 1
            except queue.Empty: pass
            except Exception: pass
            if pending and (pending >= 500 or time.time() - last > 1.0):
                with self.lock: self.conn.commit()
                pending = 0; last = time.time()
        with self.lock: self.conn.commit()

    def flush(self):
        if self.sync:
            with self.lock: self.conn.commit()
            return
        while not self.q.empty(): time.sleep(0.05)
        time.sleep(0.2)
        with self.lock: self.conn.commit()

    def close(self):
        self.stop = True
        if self.t: self.t.join(timeout=5)
        with self.lock: self.conn.commit(); self.conn.close()

    def query(self, sql, params=()):
        with self.lock:
            cur = self.conn.execute(sql, params); cols = [c[0] for c in cur.description]; return [dict(zip(cols, r)) for r in cur.fetchall()]


class SimilarityIndex:
    """k-NN over standardized feature vectors with realized outcomes. Used by the MEMORY agent."""
    def __init__(self, d, cap=20000):
        self.X = np.zeros((cap, d)); self.meta = [None] * cap; self.n = 0; self.cap = cap; self.mu = np.zeros(d); self.var = np.ones(d); self.cnt = 0

    def add(self, x, outcome: dict):
        x = np.asarray(x, float); self.cnt += 1; a = max(0.002, 1.0 / self.cnt); dlt = x - self.mu; self.mu += a * dlt; self.var = (1 - a) * (self.var + a * dlt * dlt)
        i = self.n % self.cap; self.X[i] = x; self.meta[i] = outcome; self.n += 1

    def query(self, x, k=50, regime=None):
        m = min(self.n, self.cap)
        if m < 30: return None
        sd = np.sqrt(self.var + 1e-9); Z = (self.X[:m] - self.mu) / sd; z = (np.asarray(x, float) - self.mu) / sd
        d = np.sqrt(((Z - z) ** 2).sum(1))
        idx = np.argsort(d)[:k]; nb = [self.meta[i] for i in idx]
        if regime is not None:
            same = [o for o in nb if o and o.get("regime") == regime]
            if len(same) >= 10: nb = same
        ys = np.array([o["y"] for o in nb if o]); n = len(ys)
        if n == 0: return None
        return {"n": n, "p_up": float((ys == 0).mean()), "p_down": float((ys == 1).mean()), "p_flat": float((ys == 2).mean()), "mean_dist": float(d[idx].mean())}
