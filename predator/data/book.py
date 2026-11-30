"""Sequenced L2 order-book reconstruction for Binance USD-M, Bybit v5 and OKX v5.

A book is only exposed (`view()` returns non-None) when it is fully synchronized. Any sequence
violation raises BookDesync and invalidates the book; the caller must resynchronize.
Partial depth is never presented as a reconstructed book.
"""
from __future__ import annotations
import zlib


class BookDesync(RuntimeError):
    pass


class LevelBook:
    def __init__(self, levels=20):
        self.levels = levels
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self.valid = False

    def _apply_side(self, side: dict, updates):
        for p, q in updates:
            p = float(p); q = float(q)
            if q == 0.0: side.pop(p, None)
            else: side[p] = q

    def invalidate(self):
        self.valid = False

    def view(self, n=None):
        if not self.valid or not self.bids or not self.asks: return None
        n = n or self.levels
        bids = sorted(self.bids.items(), reverse=True)[:n]
        asks = sorted(self.asks.items())[:n]
        if bids[0][0] >= asks[0][0]:  # crossed book => corrupt
            self.valid = False
            return None
        return bids, asks


class BinanceFuturesBook(LevelBook):
    """Binance USD-M diff-depth procedure (official):
    1. buffer events; 2. fetch snapshot (lastUpdateId); 3. drop events with u < lastUpdateId;
    4. first processed event must satisfy U <= lastUpdateId <= u; 5. afterwards pu == previous u.
    """
    EMPTY, BUFFERING, AWAIT_FIRST, SYNCED = "EMPTY", "BUFFERING", "AWAIT_FIRST", "SYNCED"

    def __init__(self, levels=20, max_buffer=5000):
        super().__init__(levels)
        self.state = self.EMPTY; self.buffer = []; self.last_u = None; self.snapshot_id = None; self.max_buffer = max_buffer

    def start_sync(self):
        self.state = self.BUFFERING; self.buffer = []; self.valid = False; self.bids = {}; self.asks = {}; self.last_u = None

    def on_diff(self, ev) -> bool:
        """Returns True when the book changed and is valid."""
        if self.state in (self.EMPTY, self.BUFFERING):
            if self.state == self.EMPTY: self.state = self.BUFFERING
            self.buffer.append(ev)
            if len(self.buffer) > self.max_buffer: raise BookDesync("buffer overflow while waiting for snapshot")
            return False
        return self._apply(ev)

    def load_snapshot(self, snap):
        if self.state != self.BUFFERING: raise BookDesync("snapshot loaded outside BUFFERING state")
        self.bids = {}; self.asks = {}
        self._apply_side(self.bids, snap["bids"]); self._apply_side(self.asks, snap["asks"])
        self.snapshot_id = int(snap["lastUpdateId"]); self.last_u = None; self.state = self.AWAIT_FIRST
        pending, self.buffer = self.buffer, []
        changed = False
        for ev in pending:
            if int(ev["u"]) < self.snapshot_id: continue  # step 3
            changed = self._apply(ev) or changed
        return changed

    def _apply(self, ev) -> bool:
        U, u, pu = int(ev["U"]), int(ev["u"]), int(ev.get("pu", -1))
        if self.state == self.AWAIT_FIRST:
            if u < self.snapshot_id: return False
            if not (U <= self.snapshot_id <= u):
                self._fail(f"first event does not bridge snapshot (U={U}, id={self.snapshot_id}, u={u})")
            self.state = self.SYNCED
        else:
            if pu != self.last_u: self._fail(f"sequence gap pu={pu} != last_u={self.last_u}")
        self._apply_side(self.bids, ev.get("b", [])); self._apply_side(self.asks, ev.get("a", []))
        self.last_u = u; self.valid = True
        return True

    def _fail(self, msg):
        self.valid = False; self.state = self.EMPTY
        raise BookDesync(msg)


class BybitBook(LevelBook):
    """Bybit v5 orderbook: snapshot then deltas; u must increase by exactly 1; u==1 is a service-restart snapshot."""

    def __init__(self, levels=20):
        super().__init__(levels); self.last_u = None

    def on_message(self, typ, data) -> bool:
        u = int(data["u"])
        if typ == "snapshot" or u == 1:
            self.bids = {}; self.asks = {}
            self._apply_side(self.bids, data.get("b", [])); self._apply_side(self.asks, data.get("a", []))
            self.last_u = u; self.valid = True
            return True
        if not self.valid or self.last_u is None: raise BookDesync("delta before snapshot")
        if u != self.last_u + 1:
            self.valid = False; raise BookDesync(f"bybit delta gap: u={u}, expected {self.last_u + 1}")
        self._apply_side(self.bids, data.get("b", [])); self._apply_side(self.asks, data.get("a", []))
        self.last_u = u
        return True


class OKXBook(LevelBook):
    """OKX v5 `books` channel: snapshot/update, prevSeqId chain, CRC32 checksum over the first 25 levels."""

    def __init__(self, levels=20, ct_val=1.0, verify_checksum=True):
        super().__init__(levels); self.last_seq = None; self.ct_val = ct_val; self.verify_checksum = verify_checksum
        self._raw_b: dict[float, tuple] = {}; self._raw_a: dict[float, tuple] = {}

    def _upd(self, side: dict, raw: dict, updates):
        for lvl in updates:
            ps, qs = lvl[0], lvl[1]; p = float(ps)
            if float(qs) == 0.0: side.pop(p, None); raw.pop(p, None)
            else: side[p] = float(qs) * self.ct_val; raw[p] = (ps, qs)

    def checksum(self):
        b = sorted(self._raw_b.items(), reverse=True)[:25]; a = sorted(self._raw_a.items())[:25]
        parts = []
        for i in range(max(len(b), len(a))):
            if i < len(b): parts += [b[i][1][0], b[i][1][1]]
            if i < len(a): parts += [a[i][1][0], a[i][1][1]]
        c = zlib.crc32(":".join(parts).encode()) & 0xFFFFFFFF
        return c - (1 << 32) if c >= (1 << 31) else c

    def on_message(self, action, d) -> bool:
        seq, prev = int(d["seqId"]), int(d.get("prevSeqId", -1))
        if action == "snapshot":
            self.bids = {}; self.asks = {}; self._raw_b = {}; self._raw_a = {}
            self._upd(self.bids, self._raw_b, d["bids"]); self._upd(self.asks, self._raw_a, d["asks"]); self.valid = True
        else:
            if not self.valid: raise BookDesync("okx update before snapshot")
            if seq == prev: return False  # documented heartbeat: nothing changed
            if prev != self.last_seq:
                self.valid = False; raise BookDesync(f"okx seq gap: prev={prev}, last={self.last_seq}")
            self._upd(self.bids, self._raw_b, d["bids"]); self._upd(self.asks, self._raw_a, d["asks"])
        self.last_seq = seq
        # OKX envoie checksum=0 sur le canal `books` (snapshot ET updates) :
        # 0 = pas de checksum fourni, pas un échec. Sans ce test, le premier
        # snapshot invalide le carnet définitivement (valid=False, plus aucun
        # update accepté, aucune resync possible) — prouvé en live 30 nov. 2026.
        if self.verify_checksum and "checksum" in d and int(d["checksum"]) != 0 and int(d["checksum"]) != self.checksum():
            self.valid = False; raise BookDesync("okx checksum mismatch")
        return True
