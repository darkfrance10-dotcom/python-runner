"""Data-quality accounting per (venue, symbol). Driven by event time so replays are deterministic."""
from __future__ import annotations
from collections import deque


class DataQuality:
    def __init__(self, stale_seconds=5.0, window=300.0):
        self.stale_seconds = stale_seconds; self.window = window; self.stats = {}

    def _s(self, key):
        return self.stats.setdefault(key, {"msgs": 0, "dups": 0, "gaps": 0, "resyncs": 0, "bad_ts": 0, "drops": 0,
                                           "last_ts": None, "last_book_ts": None, "problems": deque(maxlen=2000),
                                           "lat": deque(maxlen=200), "book_valid": False})

    def msg(self, key, ts, kind):
        s = self._s(key); s["msgs"] += 1
        if s["last_ts"] is not None and ts < s["last_ts"] - 5.0: s["bad_ts"] += 1; s["problems"].append(ts)
        s["last_ts"] = max(ts, s["last_ts"] or ts)
        if kind == "book": s["last_book_ts"] = ts; s["book_valid"] = True

    def problem(self, key, ts, what):  # what: dups | gaps | resyncs | drops | bad_ts
        s = self._s(key); s[what] += 1; s["problems"].append(ts)
        if what in ("resyncs", "gaps", "drops"): s["book_valid"] = False

    def latency(self, key, recv_ts, exch_ts):
        if exch_ts: self._s(key)["lat"].append(recv_ts - exch_ts)

    def age(self, key, now):
        s = self.stats.get(key)
        if not s or s["last_book_ts"] is None: return float("inf")
        return now - s["last_book_ts"]

    def is_stale(self, key, now): return self.age(key, now) > self.stale_seconds

    def score(self, key, now):
        """0..1: 1 = clean. Penalizes staleness, recent problems, invalid book, and high latency."""
        s = self.stats.get(key)
        if not s or s["last_book_ts"] is None: return 0.0
        if not s["book_valid"]: return 0.0
        sc = 1.0
        age = now - s["last_book_ts"]
        if age > self.stale_seconds: return 0.0
        sc -= min(0.4, 0.4 * age / self.stale_seconds)
        recent = sum(1 for t in s["problems"] if now - t <= self.window)
        sc -= min(0.4, 0.05 * recent)
        if s["lat"]:
            lat = sorted(s["lat"])[len(s["lat"]) // 2]
            if lat > 1.0: sc -= min(0.2, 0.05 * lat)
        return max(0.0, min(1.0, sc))

    def snapshot(self, now):
        out = {}
        for k, s in self.stats.items():
            out["%s:%s" % k] = {"score": round(self.score(k, now), 3), "age_s": None if s["last_book_ts"] is None else round(now - s["last_book_ts"], 2),
                                "msgs": s["msgs"], "dups": s["dups"], "gaps": s["gaps"], "resyncs": s["resyncs"], "drops": s["drops"], "bad_ts": s["bad_ts"]}
        return out
