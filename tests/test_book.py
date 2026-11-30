import pytest, zlib
from predator.data.book import BinanceFuturesBook, BybitBook, OKXBook, BookDesync

SNAP = {"lastUpdateId": 100, "bids": [["99", "2"], ["98", "1"]], "asks": [["101", "3"], ["102", "1"]]}


def ev(U, u, pu, b=(), a=()):
    return {"U": U, "u": u, "pu": pu, "b": [list(x) for x in b], "a": [list(x) for x in a]}


def test_binance_official_procedure_buffer_then_snapshot():
    b = BinanceFuturesBook(); b.start_sync()
    assert b.on_diff(ev(95, 99, 94, b=[("99", "9")])) is False   # u < lastUpdateId -> dropped
    assert b.on_diff(ev(100, 105, 99, b=[("100", "1")])) is False  # bridges: U<=100<=u
    assert b.on_diff(ev(106, 110, 105, a=[("101", "0")])) is False
    assert b.load_snapshot(SNAP) is True
    v = b.view()
    assert v[0][0] == (100.0, 1.0) and v[1][0] == (102.0, 1.0)   # ask 101 removed by 2nd event
    assert b.last_u == 110 and b.valid
    b.on_diff(ev(111, 112, 110, b=[("100", "5")]))
    assert b.view()[0][0] == (100.0, 5.0)


def test_binance_first_event_must_bridge():
    b = BinanceFuturesBook(); b.start_sync(); b.on_diff(ev(105, 110, 104))
    with pytest.raises(BookDesync): b.load_snapshot(SNAP)  # U=105 > lastUpdateId=100 -> snapshot too old
    assert b.view() is None


def test_binance_gap_detected_and_book_hidden():
    b = BinanceFuturesBook(); b.start_sync(); b.load_snapshot(SNAP)
    b.on_diff(ev(99, 101, 98, b=[("100", "1")]))
    assert b.valid
    with pytest.raises(BookDesync): b.on_diff(ev(103, 104, 102))  # pu != last_u(101)
    assert b.view() is None and not b.valid


def test_crossed_book_is_not_exposed():
    b = BinanceFuturesBook(); b.start_sync(); b.load_snapshot(SNAP)
    b.on_diff(ev(99, 101, 98, b=[("105", "1")]))
    assert b.view() is None


def test_bybit_sequence():
    b = BybitBook()
    b.on_message("snapshot", {"u": 5, "b": [["99", "1"]], "a": [["101", "1"]]})
    b.on_message("delta", {"u": 6, "b": [["99", "0"], ["98", "2"]], "a": []})
    assert b.view()[0][0] == (98.0, 2.0)
    with pytest.raises(BookDesync): b.on_message("delta", {"u": 8, "b": [], "a": []})
    assert b.view() is None
    b.on_message("snapshot", {"u": 1, "b": [["50", "1"]], "a": [["51", "1"]]})  # restart snapshot recovers
    assert b.view() is not None


def _okx_cs(bids, asks):
    parts = []
    for i in range(max(len(bids), len(asks))):
        if i < len(bids): parts += [bids[i][0], bids[i][1]]
        if i < len(asks): parts += [asks[i][0], asks[i][1]]
    c = zlib.crc32(":".join(parts).encode()) & 0xFFFFFFFF
    return c - (1 << 32) if c >= (1 << 31) else c


def test_okx_chain_and_checksum():
    b = OKXBook(ct_val=0.01)
    bids = [["99.5", "10", "0", "1"], ["99.0", "5", "0", "1"]]; asks = [["100.5", "4", "0", "1"], ["101.0", "8", "0", "1"]]
    b.on_message("snapshot", {"bids": bids, "asks": asks, "seqId": 10, "prevSeqId": -1, "checksum": _okx_cs(bids, asks)})
    assert b.view()[0][0] == (99.5, 0.1)  # contract -> base units
    nb = [["99.5", "0", "0", "0"]]; exp_bids = [["99.0", "5"]]; exp_asks = [["100.5", "4"], ["101.0", "8"]]
    b.on_message("update", {"bids": nb, "asks": [], "seqId": 11, "prevSeqId": 10, "checksum": _okx_cs(exp_bids, exp_asks)})
    assert b.view()[0][0][0] == 99.0
    assert b.on_message("update", {"bids": [], "asks": [], "seqId": 11, "prevSeqId": 11}) is False  # heartbeat
    with pytest.raises(BookDesync): b.on_message("update", {"bids": [], "asks": [], "seqId": 15, "prevSeqId": 13})
    assert b.view() is None


def test_okx_checksum_mismatch_invalidates():
    b = OKXBook(); bids = [["99", "1", "0", "1"]]; asks = [["101", "1", "0", "1"]]
    with pytest.raises(BookDesync):
        b.on_message("snapshot", {"bids": bids, "asks": asks, "seqId": 1, "prevSeqId": -1, "checksum": 12345})
