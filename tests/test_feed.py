import asyncio, json, pytest, websockets
from predator.data.adapters import BinanceAdapter
from predator.data.feed import FeedSupervisor
from predator.data.quality import DataQuality
from predator.data.recorder import Recorder, replay


def agg(i, p="100"):
    return json.dumps({"data": {"e": "aggTrade", "s": "BTCUSDT", "a": i, "p": p, "q": "1", "T": 1700000000000 + i, "m": False}})


def depth(U, u, pu):
    return json.dumps({"data": {"e": "depthUpdate", "s": "BTCUSDT", "T": 1700000000000 + u, "U": U, "u": u, "pu": pu, "b": [["100", "1"]], "a": [["101", "1"]]}})


@pytest.mark.asyncio
async def test_reconnect_resync_and_recording(tmp_path):
    conns = {"n": 0}

    async def handler(ws):
        conns["n"] += 1
        if conns["n"] == 1:
            await ws.send(depth(99, 101, 98)); await ws.send(agg(1)); await ws.send(agg(1)); await ws.send(agg(3))
            await asyncio.sleep(0.4); await ws.close()  # abrupt outage
        else:
            await ws.send(depth(99, 101, 98)); await ws.send(agg(3 + conns['n'])); await asyncio.sleep(0.6)

    async def fetch(url, params): return {"lastUpdateId": 100, "bids": [["99", "1"]], "asks": [["102", "1"]]}
    async with websockets.serve(handler, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        ad = BinanceAdapter(["BTCUSDT"], ws=f"ws://127.0.0.1:{port}/stream")
        ad.rest_polls = lambda: []
        events = []; q = DataQuality(stale_seconds=5)
        async def sink(ev): events.append(ev)
        rec = Recorder(str(tmp_path / "r.jsonl"))
        fs = FeedSupervisor(ad, sink, q, fetch=fetch, recorder=rec, backoff=(0.05,), stale_after=30)
        task = asyncio.create_task(fs.run()); await asyncio.sleep(2.0); fs.stop(); task.cancel()
        try: await task
        except asyncio.CancelledError: pass
        rec.close()
    kinds = [e["kind"] for e in events]
    assert "book" in kinds and kinds.count("trade") >= 3
    assert fs.reconnects >= 1 and any(e["kind"] == "gap" and e["reason"] == "disconnect" for e in events)
    st = q.stats[("binance", "BTCUSDT")]
    assert st["dups"] == 1 and st["gaps"] >= 1 and st["resyncs"] >= 1
    assert len(list(replay(str(tmp_path / "r.jsonl")))) > 0
