"""Data access for the dashboard. Reads ONLY real engine output (state.json written by the running engine + the SQLite store).
When the engine is not running / state is stale, it says so instead of showing placeholders."""
from __future__ import annotations
import json, os, sqlite3, time


def load_state(path, max_age_s=15.0):
    if not os.path.exists(path): return None, "No state file: the engine is not running (start `python -m predator run`)."
    try:
        age = time.time() - os.path.getmtime(path)
        with open(path) as f: st = json.load(f)
    except Exception as ex: return None, f"State unreadable: {ex}"
    if age > max_age_s: return st, f"STALE: state file last updated {age:.0f}s ago — engine may be stopped. Values below are the last known real state."
    return st, None


def query(db_path, sql, params=()):
    if not os.path.exists(db_path): return []
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
    try:
        cur = con.execute(sql, params); cols = [c[0] for c in cur.description]; return [dict(zip(cols, r)) for r in cur.fetchall()]
    finally: con.close()


def equity_series(db_path, limit=5000): return list(reversed(query(db_path, "SELECT ts, equity, drawdown FROM equity ORDER BY id DESC LIMIT ?", (limit,))))
def recent_trades(db_path, limit=200): return query(db_path, "SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,))
def recent_opps(db_path, limit=200): return query(db_path, "SELECT ts,symbol,tier,side,ev_bps,ev_lcb_bps,p_target,p_stop,oqi,reasons,executed FROM opportunities ORDER BY id DESC LIMIT ?", (limit,))
def model_events(db_path, limit=50): return query(db_path, "SELECT * FROM model_versions ORDER BY id DESC LIMIT ?", (limit,))
