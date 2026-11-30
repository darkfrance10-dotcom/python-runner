from predator.data.adapters import BinanceAdapter, BybitAdapter, OKXAdapter


def test_binance_parse_trade_dup_gap_and_depth():
    a = BinanceAdapter(["BTCUSDT"]); a.start_all()
    t1 = {"stream": "btcusdt@aggTrade", "data": {"e": "aggTrade", "s": "BTCUSDT", "a": 10, "p": "100.5", "q": "0.2", "T": 1700000000000, "m": True}}
    ev = a.parse(t1, 1700000000.1)
    assert ev[0]["kind"] == "trade" and ev[0]["side"] == "SELL" and ev[0]["price"] == 100.5   # m=True -> buyer was maker -> aggressive sell
    assert a.parse(t1, 1.0)[0]["kind"] == "dup"
    t2 = dict(t1); t2 = {"data": {**t1["data"], "a": 13}}
    ev = a.parse(t2, 1.0); assert [e["kind"] for e in ev] == ["gap", "trade"]
    d = {"data": {"e": "depthUpdate", "s": "BTCUSDT", "T": 1700000000500, "U": 99, "u": 101, "pu": 98, "b": [["100", "1"]], "a": [["101", "1"]]}}
    assert a.parse(d, 1.0) == []   # buffering until snapshot
    assert a.needs_snapshot("BTCUSDT")
    evs = a.apply_snapshot("BTCUSDT", {"lastUpdateId": 100, "bids": [["99", "1"]], "asks": [["102", "1"]]}, 1700000001.0)
    assert evs[0]["kind"] == "book" and evs[0]["bids"][0] == (100.0, 1.0)
    bad = {"data": {"e": "depthUpdate", "s": "BTCUSDT", "T": 1, "U": 110, "u": 111, "pu": 105, "b": [], "a": []}}
    g = a.parse(bad, 5.0); assert g[0]["kind"] == "gap" and a.needs_snapshot("BTCUSDT")


def test_binance_mark_and_liq():
    a = BinanceAdapter(["BTCUSDT"])
    m = a.parse({"data": {"e": "markPriceUpdate", "E": 1700000000000, "s": "BTCUSDT", "p": "100", "i": "99.9", "r": "0.0001", "T": 1700006400000}}, 0)[0]
    assert m["funding"] == 0.0001 and m["next_funding_ts"] == 1700006400.0
    l = a.parse({"data": {"e": "forceOrder", "o": {"s": "BTCUSDT", "S": "SELL", "q": "2", "p": "99", "ap": "98.5", "T": 1700000000000}}}, 0)[0]
    assert l["kind"] == "liq" and l["side"] == "SELL" and l["price"] == 98.5


def test_bybit_parse():
    a = BybitAdapter(["BTCUSDT"])
    s = {"topic": "orderbook.50.BTCUSDT", "type": "snapshot", "ts": 1700000000000, "data": {"s": "BTCUSDT", "b": [["99", "1"]], "a": [["101", "2"]], "u": 7, "seq": 1}}
    assert a.parse(s, 0)[0]["kind"] == "book"
    gap = {"topic": "orderbook.50.BTCUSDT", "type": "delta", "ts": 1, "data": {"s": "BTCUSDT", "b": [], "a": [], "u": 99}}
    assert a.parse(gap, 0)[0]["kind"] == "gap"
    tr = {"topic": "publicTrade.BTCUSDT", "type": "snapshot", "ts": 1, "data": [{"T": 1700000000000, "s": "BTCUSDT", "S": "Buy", "v": "0.1", "p": "100", "i": "abc"}]}
    assert a.parse(tr, 0)[0]["side"] == "BUY" and a.parse(tr, 0)[0]["kind"] == "dup"
    tk = {"topic": "tickers.BTCUSDT", "type": "snapshot", "ts": 1700000000000, "data": {"symbol": "BTCUSDT", "markPrice": "100", "indexPrice": "99.9", "fundingRate": "0.0001", "nextFundingTime": "1700006400000", "openInterest": "5000"}}
    ev = a.parse(tk, 0); assert {e["kind"] for e in ev} == {"mark", "oi"}
    assert len(a.subscribe_msgs()) == 1


def test_okx_parse_contract_conversion():
    a = OKXAdapter(["BTCUSDT"]); a.books["BTCUSDT"].verify_checksum = False
    msg = {"arg": {"channel": "books", "instId": "BTC-USDT-SWAP"}, "action": "snapshot",
           "data": [{"asks": [["101", "10", "0", "1"]], "bids": [["99", "20", "0", "1"]], "ts": "1700000000000", "seqId": 5, "prevSeqId": -1}]}
    ev = a.parse(msg, 0)[0]; assert ev["bids"][0] == (99.0, 0.2) and ev["asks"][0] == (101.0, 0.1)
    tr = {"arg": {"channel": "trades", "instId": "BTC-USDT-SWAP"}, "data": [{"instId": "BTC-USDT-SWAP", "tradeId": "1", "px": "100", "sz": "100", "side": "sell", "ts": "1700000000000"}]}
    t = a.parse(tr, 0)[0]; assert t["qty"] == 1.0 and t["side"] == "SELL"
