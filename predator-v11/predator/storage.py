import sqlite3, json, threading, time
from pathlib import Path

class Store:
    def __init__(self, path):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        with self.connect() as c:
            c.executescript('''
            CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, ts REAL, symbol TEXT, kind TEXT, payload TEXT);
            CREATE TABLE IF NOT EXISTS signals(id INTEGER PRIMARY KEY, ts REAL, symbol TEXT, action TEXT, score REAL, payload TEXT);
            CREATE TABLE IF NOT EXISTS trades(id INTEGER PRIMARY KEY, opened REAL, closed REAL, symbol TEXT, side TEXT, qty REAL, entry REAL, exit REAL, pnl REAL, reason TEXT, payload TEXT);
            CREATE TABLE IF NOT EXISTS snapshots(id INTEGER PRIMARY KEY, ts REAL, equity REAL, cash REAL, daily_pnl REAL, drawdown REAL, payload TEXT);
            ''')
    def connect(self):
        c=sqlite3.connect(self.path, timeout=15); c.row_factory=sqlite3.Row; return c
    def event(self, symbol, kind, payload, ts=None):
        with self.lock, self.connect() as c: c.execute('INSERT INTO events(ts,symbol,kind,payload) VALUES(?,?,?,?)',(ts or time.time(),symbol,kind,json.dumps(payload,default=str)))
    def signal(self, s):
        with self.lock, self.connect() as c: c.execute('INSERT INTO signals(ts,symbol,action,score,payload) VALUES(?,?,?,?,?)',(s.timestamp,s.symbol,s.action,s.score,json.dumps(s.to_dict())))
    def trade(self, p, exit_price, pnl, reason, closed=None):
        with self.lock, self.connect() as c: c.execute('INSERT INTO trades(opened,closed,symbol,side,qty,entry,exit,pnl,reason,payload) VALUES(?,?,?,?,?,?,?,?,?,?)',(p.opened_at,closed or time.time(),p.symbol,p.side,p.qty,p.entry,exit_price,pnl,reason,json.dumps(p.to_dict())))
    def snapshot(self, equity, cash, daily, dd, payload=None):
        with self.lock, self.connect() as c: c.execute('INSERT INTO snapshots(ts,equity,cash,daily_pnl,drawdown,payload) VALUES(?,?,?,?,?,?)',(time.time(),equity,cash,daily,dd,json.dumps(payload or {})))
    def rows(self, table, limit=100):
        if table not in {'events','signals','trades','snapshots'}: raise ValueError('invalid table')
        with self.connect() as c: return [dict(r) for r in c.execute(f'SELECT * FROM {table} ORDER BY id DESC LIMIT ?', (limit,)).fetchall()]
