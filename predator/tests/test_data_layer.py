"""Stage 1 tests: exchange-independent data layer (Part 6).

No real network anywhere in this file: WS/REST are injected fakes.
Cwd-independent (tmp_path + Path(__file__) only) and proxy-proof
(conftest sanitizes hostile proxy env vars at collection time).
"""
import asyncio
import json
import os
import sqlite3
from contextlib import asynccontextmanager

import pytest

from data.adapters import (BinanceVisionAdapter, BybitAdapter, OkxAdapter)
from data.adapters.base import AdapterUnavailable, ExchangeAdapter
from data.feed import DataLayer
from data.replay import Replay, replay_files
from data.state_store import StateStore
from data.store import RawStore
from data.stream import StreamManager
from data.types import (BookUpdate, Funding, Kline, Liquidation, MarkPrice,
                        OpenInterest, Trade)

NOW = 1795876776.0  # fixed "now" for canned messages (28 Nov 2026)


# ------------------------------------------------------------------- fakes

class FakeDisconnect(Exception):
    pass


class FakeWs:
    def __init__(self, messages):
        self.messages = list(messages)
        self.sent = []
        self.idx = 0

    async def send(self, msg):
        self.sent.append(msg)

    async def recv(self):
        if self.idx < len(self.messages):
            m = self.messages[self.idx]
            self.idx += 1
            return m
        raise FakeDisconnect("closed")

    async def close(self):
        pass


class FakeWsCM:
    def __init__(self, ws):
        self.ws = ws

    async def __aenter__(self):
        return self.ws

    async def __aexit__(self, *a):
        return False


def make_ws_connect(messages):
    """Return a ws_connect callable recording the URL + sent subscribe."""
    state = {"ws": None, "url": None}

    def connect(url, **kw):
        ws = FakeWs(messages)
        state["ws"] = ws
        state["url"] = url
        return FakeWsCM(ws)

    connect.state = state
    return connect


def make_rest_get(mapping):
    """mapping: list of (url-substring, payload-dict | Exception)."""
    async def rest_get(url, params=None):
        for substr, payload in mapping:
            if substr in url:
                if isinstance(payload, Exception):
                    raise payload
                return payload
        raise AdapterUnavailable(f"no fake for {url}")

    return rest_get


class FakeAdapter(ExchangeAdapter):
    """Scripted adapter: script[i] = actions of the i-th stream() call.

    Action: ("yield", event) or ("raise", exception). After the last script
    entry, the adapter keeps raising the last entry's exception (or ends).
    """
    name = "fake"

    def __init__(self, symbols, script):
        super().__init__(symbols)
        self.script = script
        self.calls = 0

    async def stream(self, symbol):
        self.calls += 1
        if self.calls - 1 < len(self.script):
            actions = self.script[self.calls - 1]
        else:
            # Script exhausted: reconnects fail cleanly instead of
            # re-delivering the same events forever.
            actions = [("raise", AdapterUnavailable("script exhausted"))]
        for kind, value in actions:
            if kind == "yield":
                yield value
            else:
                raise value


def trade(exchange="fake", sym="BTCUSDT", ts=NOW, tid="t1", price=60000.0):
    return Trade(exchange, sym, ts, ts, price, 0.5, False, trade_id=tid)


def book(exchange="fake", sym="BTCUSDT", ts=NOW, seq=None, prev=None, snap=False):
    return BookUpdate(exchange, sym, ts, ts, [(59999.0, 1.0)], [(60001.0, 1.0)],
                      is_snapshot=snap, seq=seq, prev_seq=prev)


async def drain(queue, n, timeout=5.0):
    """Collect n events from a queue (raises on timeout)."""
    out = []
    deadline = asyncio.get_running_loop().time() + timeout
    while len(out) < n:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise AssertionError(f"only {len(out)}/{n} events arrived: {out}")
        out.append(await asyncio.wait_for(queue.get(), timeout=remaining))
    return out


# ------------------------------------------------------- canned WS messages

BINANCE_TRADE = json.dumps({
    "stream": "btcusdt@aggTrade",
    "data": {"e": "aggTrade", "E": 1795876780223, "s": "BTCUSDT", "a": 4135293344,
             "p": "59428.56", "q": "0.21415", "f": 6924467937, "l": 6924467942,
             "T": 1795876780223, "m": False, "M": True}})
BINANCE_BOOK = json.dumps({
    "stream": "btcusdt@depth20",
    "data": {"e": "depthUpdate", "E": 1795876780223, "s": "BTCUSDT",
             "U": 1, "u": 100, "b": [["59428.5", "1.0"]], "a": [["59428.6", "2.0"]]}})

BYBIT_TRADE = json.dumps({
    "topic": "publicTrade.BTCUSDT", "ts": 1795876776186,
    "data": [{"T": 1795876776186, "s": "BTCUSDT", "S": "Buy", "v": "0.5",
              "p": "59400.0", "L": "PlusTick", "i": "abc-1", "BT": False}]})
BYBIT_BOOK = json.dumps({
    "topic": "orderbook.1.BTCUSDT", "ts": 1795876776186, "type": "snapshot",
    "data": {"s": "BTCUSDT", "b": [["59400", "7.107"]], "a": [["59400.1", "3.765"]],
             "u": 25216197, "seq": 857208304635}, "cts": 1795876776184})
BYBIT_TICKERS = json.dumps({
    "topic": "tickers.BTCUSDT", "ts": 1795876776186, "type": "snapshot",
    "data": {"symbol": "BTCUSDT", "markPrice": "59400.5", "indexPrice": "59400.2",
             "fundingRate": "0.0001", "nextFundingTime": "1795891200000"}})
BYBIT_LIQ = json.dumps({
    "topic": "liquidation.BTCUSDT", "ts": 1795876776186,
    "data": {"symbol": "BTCUSDT", "side": "Sell", "size": "1.5",
             "price": "59400.0", "updatedTime": 1795876776000}})

OKX_TRADE = json.dumps({
    "arg": {"channel": "trades", "instId": "BTC-USDT-SWAP"},
    "data": [{"instId": "BTC-USDT-SWAP", "tradeId": "3145851859", "px": "59388.4",
              "sz": "1.72", "side": "sell", "ts": "1795876777911", "count": "1"}]})
OKX_BOOK_SNAP = json.dumps({
    "arg": {"channel": "books5", "instId": "BTC-USDT-SWAP"}, "action": "snapshot",
    "data": [{"asks": [["59391.5", "1008.54", "0", "40"]],
              "bids": [["59391.4", "4.5", "0", "3"]],
              "ts": "1795876777911", "seqId": "100", "prevSeqId": "99"}]})
OKX_BOOK_OK = json.dumps({
    "arg": {"channel": "books5", "instId": "BTC-USDT-SWAP"}, "action": "update",
    "data": [{"asks": [["59391.6", "2.0", "0", "1"]],
              "bids": [["59391.4", "4.5", "0", "3"]],
              "ts": "1795876778911", "seqId": "101", "prevSeqId": "100"}]})
OKX_FUNDING = json.dumps({
    "arg": {"channel": "funding-rate", "instId": "BTC-USDT-SWAP"},
    "data": [{"instId": "BTC-USDT-SWAP", "fundingRate": "0.0000572870688324",
              "fundingTime": "1795881600000", "ts": "1795876777911"}]})
OKX_LIQ = json.dumps({
    "arg": {"channel": "liquidation-orders", "instType": "SWAP"},
    "data": [{"instId": "BTC-USDT-SWAP", "side": "buy", "sz": "1.5",
              "bkPx": "59300.0", "ts": "1795876777911"}]})


async def collect_stream(adapter, symbol):
    out = []
    try:
        async for ev in adapter.stream(symbol):
            out.append(ev)
    except AdapterUnavailable:
        pass
    return out


# ------------------------------------------------- 1. adapter conformance

@pytest.mark.asyncio
async def test_binance_vision_parses_trade_and_book():
    ws = make_ws_connect([BINANCE_TRADE, BINANCE_BOOK])
    ad = BinanceVisionAdapter(["BTCUSDT"], ws_connect=ws)
    evs = await collect_stream(ad, "BTCUSDT")
    assert len(evs) == 2
    t, b = evs
    assert isinstance(t, Trade) and t.exchange == "binance_vision"
    assert t.symbol == "BTCUSDT" and t.price == 59428.56 and t.qty == 0.21415
    assert t.aggressor_sell is False and t.trade_id == "4135293344"
    assert isinstance(b, BookUpdate) and b.bids == [(59428.5, 1.0)]
    assert b.asks == [(59428.6, 2.0)] and b.seq == 100
    assert "depth20@100ms" in ws.state["url"] and "aggTrade" in ws.state["url"]


@pytest.mark.asyncio
async def test_bybit_parses_trade_book_tickers_liquidation():
    ws = make_ws_connect([BYBIT_TRADE, BYBIT_BOOK, BYBIT_TICKERS, BYBIT_LIQ])
    ad = BybitAdapter(["BTCUSDT"], ws_connect=ws)
    evs = await collect_stream(ad, "BTCUSDT")
    assert len(evs) == 5  # trade + book + mark + funding + liquidation
    kinds = [type(e).__name__ for e in evs]
    assert kinds == ["Trade", "BookUpdate", "MarkPrice", "Funding", "Liquidation"]
    t, b, m, f, liq = evs
    assert t.price == 59400.0 and t.qty == 0.5 and t.aggressor_sell is False  # S=Buy
    assert b.is_snapshot and b.seq == 857208304635
    assert m.mark == 59400.5 and m.index == 59400.2
    assert f.rate == 0.0001 and f.next_funding_ts == 1795891200.0
    assert liq.side == "short" and liq.price == 59400.0 and liq.qty == 1.5  # Sell liquidates a long
    sub = json.loads(ws.state["ws"].sent[0])
    assert sub["op"] == "subscribe" and "publicTrade.BTCUSDT" in sub["args"]
    # No liquidation topic: Bybit linear rejects it ("handler not found") and
    # one bad topic kills the whole subscribe (proven live, run 46158505201).
    assert not any("liquidation" in a for a in sub["args"])


@pytest.mark.asyncio
async def test_rejected_subscribe_fails_loud_not_silent():
    """A subscribe rejection must raise, never hang the stream silently."""
    ws = make_ws_connect([json.dumps({
        "success": False, "ret_msg": "error:handler not found,topic:liquidation.BTCUSDT",
        "conn_id": "x", "req_id": "", "op": "subscribe"})])
    ad = BybitAdapter(["BTCUSDT"], ws_connect=ws)
    with pytest.raises(AdapterUnavailable, match="handler not found"):
        async for _ in ad.stream("BTCUSDT"):
            pass
    ws_okx = make_ws_connect([json.dumps({
        "event": "error", "code": "60012", "msg": "Invalid channel"})])
    ad_okx = OkxAdapter(["BTCUSDT"], ws_connect=ws_okx)
    with pytest.raises(AdapterUnavailable, match="Invalid channel"):
        async for _ in ad_okx.stream("BTCUSDT"):
            pass


@pytest.mark.asyncio
async def test_okx_parses_trade_book_funding_and_symbol_mapping():
    ws = make_ws_connect([OKX_TRADE, OKX_BOOK_SNAP, OKX_BOOK_OK, OKX_FUNDING, OKX_LIQ])
    ad = OkxAdapter(["BTCUSDT"], ws_connect=ws)
    assert ad.to_exchange_symbol("BTCUSDT") == "BTC-USDT-SWAP"
    assert ad.from_exchange_symbol("BTC-USDT-SWAP") == "BTCUSDT"
    evs = await collect_stream(ad, "BTCUSDT")
    assert len(evs) == 5
    t, snap, upd, f, liq = evs
    assert isinstance(t, Trade) and t.aggressor_sell is True  # side=sell
    assert t.trade_id == "3145851859" and t.price == 59388.4
    assert snap.is_snapshot and snap.seq == 100 and snap.prev_seq == 99
    assert upd.seq == 101 and upd.prev_seq == 100 and not upd.is_snapshot
    assert isinstance(f, Funding) and f.rate == pytest.approx(0.0000572870688324)
    # Liquidation row carries its own instId (subscribe uses instType).
    assert isinstance(liq, Liquidation) and liq.symbol == "BTCUSDT"
    assert liq.side == "long" and liq.price == 59300.0 and liq.qty == 1.5
    sub = json.loads(ws.state["ws"].sent[0])
    assert {"channel": "books5", "instId": "BTC-USDT-SWAP"} in sub["args"]
    assert {"channel": "liquidation-orders", "instType": "SWAP"} in sub["args"]


@pytest.mark.asyncio
async def test_adapter_rest_methods_typed_and_soft_fail():
    # OKX REST with canned payloads -> typed results.
    rest = make_rest_get([
        ("funding-rate", {"data": [{"fundingRate": "0.0001", "fundingTime": "1795881600000"}]}),
        ("open-interest", {"data": [{"oi": "12345.5", "ts": "1795876777000"}]}),
        ("mark-price", {"data": [{"markPx": "59400.5", "ts": "1795876777000"}]}),
        ("candles", {"data": [["1795876740000", "59400", "59410", "59390", "59405", "12.5", "0"]]}),
    ])
    okx = OkxAdapter(["BTCUSDT"], rest_get=rest)
    f = await okx.get_funding("BTCUSDT")
    assert isinstance(f, Funding) and f.rate == 0.0001
    oi = await okx.get_open_interest("BTCUSDT")
    assert isinstance(oi, OpenInterest) and oi.oi == 12345.5
    m = await okx.get_mark_price("BTCUSDT")
    assert isinstance(m, MarkPrice) and m.mark == 59400.5
    # Mark-price fallback: primary endpoint down -> singular ticker's markPx.
    rest_fb = make_rest_get([
        ("public/mark-price", AdapterUnavailable("REST -> HTTP 404")),
        ("market/ticker", {"data": [{"markPx": "59401.5", "ts": "1795876777000"}]}),
    ])
    okx_fb = OkxAdapter(["BTCUSDT"], rest_get=rest_fb)
    m2 = await okx_fb.get_mark_price("BTCUSDT")
    assert m2.mark == 59401.5 and okx_fb.available is True
    kl = await okx.get_klines("BTCUSDT")
    assert len(kl) == 1 and isinstance(kl[0], Kline) and kl[0].close == 59405.0

    # Bybit REST is 403 from US runners: soft fail, never a crash.
    rest403 = make_rest_get([("api.bybit.com", AdapterUnavailable("REST -> HTTP 403"))])
    bybit = BybitAdapter(["BTCUSDT"], rest_get=rest403)
    with pytest.raises(AdapterUnavailable):
        await bybit.get_funding("BTCUSDT")
    assert bybit.available is False
    with pytest.raises(AdapterUnavailable):
        await bybit.get_open_interest("BTCUSDT")

    # Spot has no funding / OI / liquidations: explicit soft fail, not zeros.
    vision = BinanceVisionAdapter(["BTCUSDT"], rest_get=make_rest_get([]))
    for coro in (vision.get_funding("BTCUSDT"), vision.get_open_interest("BTCUSDT"),
                 vision.get_liquidations("BTCUSDT")):
        with pytest.raises(AdapterUnavailable):
            await coro


def test_all_adapters_share_the_interface():
    for cls in (BinanceVisionAdapter, BybitAdapter, OkxAdapter):
        ad = cls(["BTCUSDT", "ETHUSDT", "SOLUSDT"])
        assert ad.market in ("spot", "perp")
        for method in ("get_funding", "get_open_interest", "get_mark_price",
                       "get_klines", "get_liquidations", "stream"):
            assert callable(getattr(ad, method)), (cls.__name__, method)
        assert ad.symbols == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]


# ------------------------------------------------- 2. reconnect / backoff

@pytest.mark.asyncio
async def test_reconnect_backoff_sequence():
    """Failing adapter: sleeps must be 1, 2, 4 (base 1s, x2) then stop."""
    delays = []

    async def fake_sleep(delay):
        delays.append(delay)
        if len(delays) >= 3:
            raise asyncio.CancelledError()

    ad = FakeAdapter(["BTCUSDT"], [[("raise", AdapterUnavailable("down"))]])
    mgr = StreamManager([ad], ["BTCUSDT"], sleep=fake_sleep)
    with pytest.raises(asyncio.CancelledError):
        await mgr._run_feed(ad, "BTCUSDT")
    assert delays == [1.0, 2.0, 4.0]
    assert mgr.health()["fake:BTCUSDT"].reconnects == 3


@pytest.mark.asyncio
async def test_reconnect_recovers_and_delivers():
    script = [[("raise", AdapterUnavailable("down"))],
              [("raise", AdapterUnavailable("down"))],
              [("yield", trade(tid="r1")), ("yield", trade(tid="r2")),
               ("raise", AdapterUnavailable("down"))]]
    ad = FakeAdapter(["BTCUSDT"], script)
    q = asyncio.Queue(100)
    mgr = StreamManager([ad], ["BTCUSDT"], queue=q, sleep=_instant_sleep)
    await mgr.start()
    try:
        evs = await drain(q, 2)
        assert [e.trade_id for e in evs] == ["r1", "r2"]
        assert mgr.health()["fake:BTCUSDT"].reconnects >= 2
    finally:
        await mgr.stop()


async def _instant_sleep(delay):
    # No real waiting, but MUST yield to the event loop once: awaiting a
    # coroutine that never awaits runs inline and would starve every other
    # task (the reconnect loop would spin forever without delivering events).
    await asyncio.sleep(0)


# --------------------------------------- 3. sequence gaps + duplicates

@pytest.mark.asyncio
async def test_okx_sequence_gap_flagged_not_filled():
    script = [[("yield", book(seq=100, prev=99, snap=True)),
               ("yield", book(seq=101, prev=100)),
               ("yield", book(seq=106, prev=105)),  # gap: prev 105 != last 101
               ("raise", AdapterUnavailable("done"))]]
    ad = FakeAdapter(["BTCUSDT"], script)
    q = asyncio.Queue(100)
    mgr = StreamManager([ad], ["BTCUSDT"], queue=q, sleep=_instant_sleep)
    await mgr.start()
    try:
        evs = await drain(q, 3)  # the gap-exposing event is real: still delivered
        assert [e.seq for e in evs] == [100, 101, 106]
        h = mgr.health()["fake:BTCUSDT"]
        assert h.gaps == 1 and h.needs_resync is True
    finally:
        await mgr.stop()


@pytest.mark.asyncio
async def test_monotonic_seq_gap_and_duplicate_book_dropped():
    script = [[("yield", book(seq=10, snap=True)),
               ("yield", book(seq=11)),
               ("yield", book(seq=13)),   # gap: 12 missing
               ("yield", book(seq=11)),   # stale duplicate: dropped
               ("raise", AdapterUnavailable("done"))]]
    ad = FakeAdapter(["BTCUSDT"], script)
    q = asyncio.Queue(100)
    mgr = StreamManager([ad], ["BTCUSDT"], queue=q, sleep=_instant_sleep)
    await mgr.start()
    try:
        evs = await drain(q, 3)
        assert [e.seq for e in evs] == [10, 11, 13]
        h = mgr.health()["fake:BTCUSDT"]
        assert h.gaps == 1 and h.duplicates == 1
        await asyncio.sleep(0.05)
        assert q.empty()  # the duplicate never reached the queue
    finally:
        await mgr.stop()


@pytest.mark.asyncio
async def test_duplicate_trade_dropped():
    script = [[("yield", trade(tid="dup")),
               ("yield", trade(tid="dup")),  # same trade id: duplicate
               ("yield", trade(tid="other")),
               ("raise", AdapterUnavailable("done"))]]
    ad = FakeAdapter(["BTCUSDT"], script)
    q = asyncio.Queue(100)
    mgr = StreamManager([ad], ["BTCUSDT"], queue=q, sleep=_instant_sleep)
    await mgr.start()
    try:
        evs = await drain(q, 2)
        assert [e.trade_id for e in evs] == ["dup", "other"]
        assert mgr.health()["fake:BTCUSDT"].duplicates == 1
        assert mgr.duplicates_total == 1
    finally:
        await mgr.stop()


@pytest.mark.asyncio
async def test_health_reports_clock_offset_and_status():
    ad = FakeAdapter(["BTCUSDT"], [[("yield", trade()), ("raise", AdapterUnavailable("done"))]])
    q = asyncio.Queue(100)
    mgr = StreamManager([ad], ["BTCUSDT"], queue=q, sleep=_instant_sleep)
    await mgr.start()
    try:
        await drain(q, 1)
        h = mgr.health()["fake:BTCUSDT"]
        assert h.status in ("ok", "stale")  # a message arrived recently
        assert isinstance(h.clock_offset_s, float)
        assert h.events == 1
    finally:
        await mgr.stop()


# --------------------------------------- 4. raw store + replay equality

def test_raw_store_write_and_deterministic_replay(tmp_path):
    evs = [trade(tid=f"t{i}", ts=NOW + i) for i in range(10)]
    evs += [book(seq=100 + i, ts=NOW + 100 + i) for i in range(5)]
    evs.append(Funding("okx", "BTCUSDT", NOW + 200, NOW + 200, 0.0001))
    store = RawStore(root=tmp_path / "raw", fsync_every=5)
    for e in evs:
        assert store.write(e) is True
    store.close()
    assert store.written == len(evs) and store.dropped == 0
    replayed = list(replay_files(store.list_files()))
    assert [e.to_dict() for e in replayed] == [e.to_dict() for e in evs]
    # Replay is re-iterable and identical a second time (deterministic).
    assert [e.to_dict() for e in Replay(store.list_files())] == [e.to_dict() for e in evs]


def test_raw_store_rotates_by_size_and_replay_covers_all(tmp_path):
    store = RawStore(root=tmp_path / "raw", max_bytes=200, fsync_every=1000)
    evs = [trade(tid=f"t{i}", ts=NOW + i) for i in range(30)]
    for e in evs:
        store.write(e)
    store.close()
    files = store.list_files()
    assert len(files) > 1  # rotation happened
    replayed = list(replay_files(files))
    assert [e.to_dict() for e in replayed] == [e.to_dict() for e in evs]


def test_raw_store_write_after_close_reopens(tmp_path):
    store = RawStore(root=tmp_path / "raw")
    assert store.write(trade()) is True
    store.close()
    # Writing after close reopens the file: no raise, no silent loss.
    assert store.write(trade(tid="t2")) is True
    store.close()
    replayed = list(replay_files(store.list_files()))
    assert [e.trade_id for e in replayed] == ["t1", "t2"]


# ------------------------------------------------- 5. versioned state store

def test_state_store_roundtrip_and_version_handling(tmp_path):
    db = tmp_path / "state.db"
    s = StateStore(db)
    assert s.load_state("missing") is None
    assert s.list_states() == []
    s.save_state("ofi_BTCUSDT_300", 1, '{"w": [0.1, 0.2]}', "run-1")
    rec = s.load_state("ofi_BTCUSDT_300", expected_version=1)
    assert rec is not None and rec.version == 1 and rec.run_id == "run-1"
    assert rec.payload_json() == {"w": [0.1, 0.2]} and rec.version_mismatch is False
    # Overwrite with a newer version.
    s.save_state("ofi_BTCUSDT_300", 2, '{"w": [0.3]}', "run-2")
    rec = s.load_state("ofi_BTCUSDT_300", expected_version=2)
    assert rec.version == 2 and rec.payload_json() == {"w": [0.3]}
    # Old version loads WITH a warning flag, never a crash.
    rec = s.load_state("ofi_BTCUSDT_300", expected_version=99)
    assert rec is not None and rec.version_mismatch is True
    assert rec.payload_json() == {"w": [0.3]}
    assert [x["name"] for x in s.list_states()] == ["ofi_BTCUSDT_300"]
    s.delete_state("ofi_BTCUSDT_300")
    assert s.load_state("ofi_BTCUSDT_300") is None
    s.close()


def test_state_store_rejects_invalid_json_and_survives_corruption(tmp_path):
    db = tmp_path / "state.db"
    s = StateStore(db)
    with pytest.raises(ValueError):
        s.save_state("bad", 1, "{not json", "run-1")
    assert s.load_state("bad") is None
    s.save_state("good", 1, '{"a": 1}', "run-1")
    s.close()
    # Corrupt the stored payload by hand: load must warn + return None.
    conn = sqlite3.connect(str(db))
    conn.execute("UPDATE states SET payload='{corrupt' WHERE name='good'")
    conn.commit()
    conn.close()
    s2 = StateStore(db)
    assert s2.load_state("good") is None
    s2.close()


def test_state_store_persists_across_reopen(tmp_path):
    db = tmp_path / "state.db"
    s = StateStore(db)
    s.save_state("risk", 1, '{"peak": 1000.0, "max_dd": 0.0204}', "run-9")
    s.close()
    s2 = StateStore(db)  # new process / new relay: state survives
    rec = s2.load_state("risk")
    assert rec is not None and rec.payload_json()["max_dd"] == pytest.approx(0.0204)
    s2.close()


# ------------------------------------------------- 6. harness: proxy-proof

def test_proxy_env_neutralized_before_bot_construction(tmp_path):
    """Audit F-01: bracketed-IPv6 no_proxy must never crash bot startup."""
    from tests.conftest import sanitize_proxy_env
    from config import load_config
    from telegram_ui.bot import PredatorBot
    from engine.trading_engine import TradingEngine
    from engine.portfolio import Portfolio
    from risk.risk_manager import RiskManager

    os.environ["no_proxy"] = "[::1],[fd8b:4f84:7d32:99::1],localhost"
    os.environ["NO_PROXY"] = "[::1]"
    os.environ["HTTP_PROXY"] = "http://proxy:8080"
    removed = sanitize_proxy_env()
    assert "no_proxy" in removed and "NO_PROXY" in removed
    assert "[" not in os.environ.get("no_proxy", "")
    # The bot must now construct (httpx no longer sees the hostile values).
    cfg = load_config({"TELEGRAM_BOT_TOKEN": "123456:" + "A" * 35,
                       "TELEGRAM_AUTHORIZED_USER_ID": "42"})
    eng = TradingEngine(Portfolio(1000), RiskManager(), ["BTCUSDT"],
                        model_dir=str(tmp_path))
    bot = PredatorBot(cfg, eng)
    assert bot.answer("balance", [])
    # Restore the environment for the rest of the suite.
    for name in ("no_proxy", "NO_PROXY", "HTTP_PROXY"):
        os.environ.pop(name, None)


# ------------------------------------------------- 7. data layer degradation

@pytest.mark.asyncio
async def test_data_layer_starts_with_no_adapters(tmp_path):
    layer = DataLayer(symbols=["BTCUSDT"], adapters=[],
                      store=RawStore(root=tmp_path / "raw"))
    await layer.start()  # must not raise with zero sources
    assert layer.health()["feeds"] == {}
    await layer.stop()


@pytest.mark.asyncio
async def test_data_layer_serves_spot_when_perps_down(tmp_path):
    down = FakeAdapter(["BTCUSDT"], [[("raise", AdapterUnavailable("403"))]])
    down.name = "bybit"  # pretend to be a dead perps feed
    up = FakeAdapter(["BTCUSDT"], [[("yield", trade(tid="s1")),
                                    ("yield", trade(tid="s2")),
                                    ("raise", AdapterUnavailable("done"))]])
    up.name = "binance_vision"
    layer = DataLayer(symbols=["BTCUSDT"], adapters=[down, up],
                      store=RawStore(root=tmp_path / "raw"))
    await layer.start()
    try:
        gen = layer.events()
        ev = await asyncio.wait_for(gen.__anext__(), timeout=10)
        assert isinstance(ev, Trade) and ev.trade_id == "s1"
        await gen.aclose()
        # Wait until the consumer recorded both trades (no race with stop()).
        deadline = asyncio.get_running_loop().time() + 10
        while layer.store.written < 2:
            assert asyncio.get_running_loop().time() < deadline, "store stalled"
            await asyncio.sleep(0.01)
        # The dead perps feed is reported down; the layer still runs.
        health = layer.health()
        assert health["feeds"]["bybit:BTCUSDT"]["status"] in ("down", "stale")
        assert health["store"]["written"] >= 2
    finally:
        await layer.stop()
    # The recording holds exactly what the engine saw, in order.
    replayed = list(replay_files((tmp_path / "raw").glob("*.jsonl*")))
    assert [e.trade_id for e in replayed if isinstance(e, Trade)] == ["s1", "s2"]
