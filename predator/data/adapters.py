"""Exchange adapters: build connection params and parse raw messages into normalized events.

Adapters own their order books. Live connectivity is in feed.py. Parsers are unit-tested against
documented message formats; live behaviour could not be verified in the build sandbox (no exchange access).
"""
from __future__ import annotations
import json
from . import book as B
from .. import types as T

BYBIT_SYMS = {"BTCUSDT": "BTCUSDT", "ETHUSDT": "ETHUSDT", "SOLUSDT": "SOLUSDT"}
OKX_INST = {"BTCUSDT": "BTC-USDT-SWAP", "ETHUSDT": "ETH-USDT-SWAP", "SOLUSDT": "SOL-USDT-SWAP"}
# contract value (base-asset units per contract) -- VERIFY with GET /api/v5/public/instruments (fetched at startup when online)
OKX_CT_VAL = {"BTC-USDT-SWAP": 0.01, "ETH-USDT-SWAP": 0.1, "SOL-USDT-SWAP": 1.0}


class Adapter:
    venue = "?"
    heartbeat_msg = None       # app-level ping payload (None => rely on websocket ping frames)
    heartbeat_every = 15.0

    def __init__(self, symbols, levels=20):
        self.symbols = list(symbols); self.levels = levels

    def url(self): raise NotImplementedError
    def subscribe_msgs(self): return []
    def parse(self, msg, recv_ts): raise NotImplementedError
    def rest_polls(self): return []   # list of (interval_s, url, params, parser(json, ts)->events)
    def needs_snapshot(self, symbol): return False
    def snapshot_url(self, symbol): return None
    def apply_snapshot(self, symbol, snap, recv_ts): return []
    def resync(self, symbol): pass
    def books_ready(self): return False


def _levels(book_view):
    bids, asks = book_view
    return [(p, q) for p, q in bids], [(p, q) for p, q in asks]


class BinanceAdapter(Adapter):
    venue = "binance"
    WS = "wss://fstream.binance.com/stream"
    REST = "https://fapi.binance.com"

    def __init__(self, symbols, levels=20, ws=None, rest=None):
        super().__init__(symbols, levels)
        self.ws = ws or self.WS; self.rest = rest or self.REST
        self.books = {s: B.BinanceFuturesBook(levels) for s in symbols}
        self.last_agg = {}

    def url(self):
        st = []
        for s in self.symbols:
            x = s.lower(); st += [f"{x}@aggTrade", f"{x}@depth@100ms", f"{x}@markPrice@1s", f"{x}@forceOrder"]
        return self.ws + "?streams=" + "/".join(st)

    def needs_snapshot(self, symbol): return self.books[symbol].state == B.BinanceFuturesBook.BUFFERING
    def snapshot_url(self, symbol): return self.rest + "/fapi/v1/depth", {"symbol": symbol, "limit": 1000}
    def resync(self, symbol): self.books[symbol].start_sync()

    def start_all(self):
        for b in self.books.values(): b.start_sync()

    def apply_snapshot(self, symbol, snap, recv_ts):
        bk = self.books[symbol]
        if bk.load_snapshot(snap):
            v = bk.view()
            if v: return [T.book(recv_ts, self.venue, symbol, *_levels(v))]
        return []

    def rest_polls(self):
        def oi_parser(js, ts): return [T.oi(js["time"] / 1000.0, self.venue, js["symbol"], js["openInterest"])]
        return [(10.0, self.rest + "/fapi/v1/openInterest", {"symbol": s}, oi_parser) for s in self.symbols]

    def parse(self, msg, recv_ts):
        d = msg.get("data", msg); e = d.get("e"); out = []
        if e == "aggTrade":
            s = d["s"]; aid = int(d["a"]); last = self.last_agg.get(s)
            if last is not None and aid <= last: return [{"kind": "dup", "venue": self.venue, "symbol": s, "ts": recv_ts}]
            ev_list = []
            if last is not None and aid > last + 1:
                ev_list.append(T.gap(d["T"] / 1000.0, self.venue, s, f"aggTrade id gap {last}->{aid}"))
            self.last_agg[s] = aid
            ev_list.append(T.trade(d["T"] / 1000.0, self.venue, s, d["p"], d["q"], "SELL" if d["m"] else "BUY", aid))
            return ev_list
        if e == "depthUpdate":
            s = d["s"]; bk = self.books[s]
            try:
                changed = bk.on_diff(d)
            except B.BookDesync as ex:
                bk.start_sync(); return [T.gap(recv_ts, self.venue, s, "desync: " + str(ex))]
            if changed:
                v = bk.view()
                if v: out.append(T.book(d["T"] / 1000.0 if "T" in d else recv_ts, self.venue, s, *_levels(v)))
            return out
        if e == "markPriceUpdate":
            return [T.mark(d["E"] / 1000.0, self.venue, d["s"], float(d["p"]), float(d["i"]), float(d["r"]), d["T"] / 1000.0)]
        if e == "forceOrder":
            o = d["o"]
            return [T.liq(o["T"] / 1000.0, self.venue, o["s"], o["S"], float(o["q"]), float(o.get("ap") or o["p"]))]
        return out


class BybitAdapter(Adapter):
    venue = "bybit"
    WS = "wss://stream.bybit.com/v5/public/linear"
    heartbeat_msg = json.dumps({"op": "ping"})
    heartbeat_every = 20.0

    def __init__(self, symbols, levels=20, ws=None):
        super().__init__(symbols, levels); self.ws = ws or self.WS
        self.books = {s: B.BybitBook(levels) for s in symbols}; self.tick = {s: {} for s in symbols}; self.seen_trade = {}

    def url(self): return self.ws

    def subscribe_msgs(self):
        args = []
        for s in self.symbols: args += [f"orderbook.50.{s}", f"publicTrade.{s}", f"tickers.{s}", f"allLiquidation.{s}"]
        return [json.dumps({"op": "subscribe", "args": args[i:i + 10]}) for i in range(0, len(args), 10)]

    def parse(self, msg, recv_ts):
        topic = msg.get("topic", "")
        if not topic: return []
        d = msg["data"]
        if topic.startswith("orderbook"):
            s = d["s"]; bk = self.books[s]
            try:
                ch = bk.on_message(msg["type"], d)
            except B.BookDesync as ex:
                return [T.gap(recv_ts, self.venue, s, "desync: " + str(ex))]
            v = bk.view()
            return [T.book(msg["ts"] / 1000.0, self.venue, s, *_levels(v))] if (ch and v) else []
        if topic.startswith("publicTrade"):
            out = []
            for t in d:
                key = (t["s"], t["i"])
                if key in self.seen_trade: out.append({"kind": "dup", "venue": self.venue, "symbol": t["s"], "ts": recv_ts}); continue
                self.seen_trade[key] = 1
                if len(self.seen_trade) > 50000:
                    for k in list(self.seen_trade)[:25000]: self.seen_trade.pop(k, None)
                out.append(T.trade(t["T"] / 1000.0, self.venue, t["s"], t["p"], t["v"], "BUY" if t["S"] == "Buy" else "SELL", t["i"]))
            return out
        if topic.startswith("tickers"):
            s = d["symbol"]; st = self.tick[s]; st.update({k: v for k, v in d.items() if v not in (None, "")})  # deltas are partial
            out = []
            if "markPrice" in st:
                out.append(T.mark(msg["ts"] / 1000.0, self.venue, s, float(st["markPrice"]), float(st.get("indexPrice", 0) or 0) or None,
                                  float(st["fundingRate"]) if "fundingRate" in st else None,
                                  float(st["nextFundingTime"]) / 1000.0 if "nextFundingTime" in st else None))
            if "openInterest" in st: out.append(T.oi(msg["ts"] / 1000.0, self.venue, s, st["openInterest"]))
            return out
        if topic.startswith("allLiquidation"):
            return [T.liq(x["T"] / 1000.0, self.venue, x["s"], "SELL" if x["S"] == "Buy" else "BUY", x["v"], x["p"]) for x in d]
        return []


class OKXAdapter(Adapter):
    venue = "okx"
    WS = "wss://ws.okx.com:8443/ws/v5/public"
    heartbeat_msg = "ping"
    heartbeat_every = 20.0

    def __init__(self, symbols, levels=20, ws=None, ct_val=None):
        super().__init__(symbols, levels); self.ws = ws or self.WS
        self.inst = {s: OKX_INST[s] for s in symbols}; self.rev = {v: k for k, v in self.inst.items()}
        cv = ct_val or OKX_CT_VAL
        self.books = {s: B.OKXBook(levels, ct_val=cv[self.inst[s]]) for s in symbols}
        self.ct = {s: cv[self.inst[s]] for s in symbols}; self.funding = {}; self.seen_trade = {}

    def url(self): return self.ws

    def subscribe_msgs(self):
        args = []
        for s in self.symbols:
            i = self.inst[s]
            args += [{"channel": "books", "instId": i}, {"channel": "trades", "instId": i}, {"channel": "mark-price", "instId": i},
                     {"channel": "funding-rate", "instId": i}, {"channel": "open-interest", "instId": i}]
        return [json.dumps({"op": "subscribe", "args": args[i:i + 20]}) for i in range(0, len(args), 20)]

    def parse(self, msg, recv_ts):
        if not isinstance(msg, dict) or "arg" not in msg or "data" not in msg: return []
        ch = msg["arg"]["channel"]; inst = msg["arg"].get("instId"); s = self.rev.get(inst)
        if s is None: return []
        out = []
        if ch == "books":
            for d in msg["data"]:
                try:
                    changed = self.books[s].on_message(msg.get("action", "update"), d)
                except B.BookDesync as ex:
                    return [T.gap(recv_ts, self.venue, s, "desync: " + str(ex))]
                v = self.books[s].view()
                if changed and v: out.append(T.book(int(d["ts"]) / 1000.0, self.venue, s, *_levels(v)))
        elif ch == "trades":
            for t in msg["data"]:
                key = (s, t["tradeId"])
                if key in self.seen_trade: out.append({"kind": "dup", "venue": self.venue, "symbol": s, "ts": recv_ts}); continue
                self.seen_trade[key] = 1
                if len(self.seen_trade) > 50000:
                    for k in list(self.seen_trade)[:25000]: self.seen_trade.pop(k, None)
                out.append(T.trade(int(t["ts"]) / 1000.0, self.venue, s, t["px"], float(t["sz"]) * self.ct[s], t["side"].upper(), t["tradeId"]))
        elif ch == "funding-rate":
            for d in msg["data"]: self.funding[s] = (float(d["fundingRate"]), int(d["nextFundingTime"]) / 1000.0)
        elif ch == "mark-price":
            for d in msg["data"]:
                fr = self.funding.get(s)
                out.append(T.mark(int(d["ts"]) / 1000.0, self.venue, s, float(d["markPx"]), None, fr[0] if fr else None, fr[1] if fr else None))
        elif ch == "open-interest":
            for d in msg["data"]: out.append(T.oi(int(d["ts"]) / 1000.0, self.venue, s, float(d["oiCcy"])))
        return out


ADAPTERS = {"binance": BinanceAdapter, "bybit": BybitAdapter, "okx": OKXAdapter}
