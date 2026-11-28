#!/usr/bin/env python3
"""Probe Bybit + OKX public REST/WS reachability from this host (GitHub Actions runner).

Same method as probe_binance.py: one endpoint at a time, serialized, read-only,
no secrets. Also re-probes Binance Vision spot WS as a control (known good).

Usage: python probe_exchanges.py [--out probe_exchanges_results.json]
Prints one line per probe + a JSON summary block at the end.
"""
import argparse
import asyncio
import json
import time
import urllib.request
import urllib.error

# (name, url) — probed strictly in order, one at a time.
REST = [
    ("bybit tickers linear BTCUSDT", "https://api.bybit.com/v5/market/tickers?category=linear&symbol=BTCUSDT"),
    ("bybit orderbook linear BTCUSDT", "https://api.bybit.com/v5/market/orderbook?category=linear&symbol=BTCUSDT&limit=5"),
    ("bybit funding history BTCUSDT", "https://api.bybit.com/v5/market/funding/history?category=linear&symbol=BTCUSDT&limit=1"),
    ("okx tickers BTC-USDT-SWAP", "https://www.okx.com/api/v5/market/tickers?instType=SWAP&instId=BTC-USDT-SWAP"),
    ("okx books BTC-USDT-SWAP", "https://www.okx.com/api/v5/market/books?instId=BTC-USDT-SWAP&sz=5"),
    ("okx funding rate BTC-USDT-SWAP", "https://www.okx.com/api/v5/public/funding-rate?instId=BTC-USDT-SWAP"),
    ("binance-vision ticker BTCUSDT (control)", "https://data-api.binance.vision/api/v3/ticker/24hr?symbol=BTCUSDT"),
]

# (name, url, subscribe payload or None, predicate: first data message?)
WS = [
    ("bybit public linear trades+book",
     "wss://stream.bybit.com/v5/public/linear",
     {"op": "subscribe", "args": ["publicTrade.BTCUSDT", "orderbook.1.BTCUSDT"]}),
    ("okx public trades+books",
     "wss://ws.okx.com:8443/ws/v5/public",
     {"op": "subscribe", "args": [{"channel": "trades", "instId": "BTC-USDT-SWAP"},
                                   {"channel": "books", "instId": "BTC-USDT-SWAP"}]}),
    ("binance-vision spot aggTrade (control)",
     "wss://data-stream.binance.vision/stream?streams=btcusdt@aggTrade",
     None),
]


def probe_rest(name, url):
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "probe/1.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            body = r.read()
            dt = (time.monotonic() - t0) * 1000
            print(f"REST {name}: HTTP {r.status} {dt:.0f}ms {body[:200]!r}", flush=True)
            return {"name": name, "kind": "rest", "url": url, "ok": True,
                    "http_status": r.status, "latency_ms": round(dt),
                    "sample": body[:200].decode("utf-8", "replace")}
    except urllib.error.HTTPError as e:
        dt = (time.monotonic() - t0) * 1000
        body = e.read()[:200] if hasattr(e, "read") else b""
        print(f"REST {name}: HTTP {e.code} {dt:.0f}ms {body!r}", flush=True)
        return {"name": name, "kind": "rest", "url": url, "ok": False,
                "http_status": e.code, "latency_ms": round(dt),
                "error": f"HTTP {e.code}", "sample": body.decode("utf-8", "replace")}
    except Exception as e:
        dt = (time.monotonic() - t0) * 1000
        print(f"REST {name}: ERROR {type(e).__name__}: {e} ({dt:.0f}ms)", flush=True)
        return {"name": name, "kind": "rest", "url": url, "ok": False,
                "latency_ms": round(dt), "error": f"{type(e).__name__}: {e}"}


async def probe_ws(name, url, subscribe):
    import websockets
    t0 = time.monotonic()
    try:
        async with websockets.connect(url, open_timeout=10) as ws:
            if subscribe is not None:
                await ws.send(json.dumps(subscribe))
            # First *data* message: skip subscription acks / pings.
            first = None
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                raw = await asyncio.wait_for(ws.recv(), timeout=max(0.1, deadline - time.monotonic()))
                d = json.loads(raw)
                if isinstance(d, dict) and ("event" in d or d.get("op") == "subscribe"
                                           or d.get("success") is True and "topic" not in d):
                    continue  # subscription ack, not market data
                first = raw
                break
            dt = (time.monotonic() - t0) * 1000
            if first is None:
                print(f"WS {name}: CONNECTED but no data message in 10s ({dt:.0f}ms)", flush=True)
                return {"name": name, "kind": "ws", "url": url, "ok": False,
                        "latency_ms": round(dt), "error": "connected, no data in 10s"}
            print(f"WS {name}: OK {dt:.0f}ms {first[:200]!r}", flush=True)
            return {"name": name, "kind": "ws", "url": url, "ok": True,
                    "latency_ms": round(dt),
                    "sample": first[:200].decode("utf-8", "replace") if isinstance(first, bytes) else first[:200]}
    except Exception as e:
        dt = (time.monotonic() - t0) * 1000
        status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
        print(f"WS {name}: ERROR {type(e).__name__} status={status}: {str(e)[:160]} ({dt:.0f}ms)", flush=True)
        return {"name": name, "kind": "ws", "url": url, "ok": False,
                "latency_ms": round(dt),
                "error": f"{type(e).__name__} status={status}: {str(e)[:160]}"}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="probe_exchanges_results.json")
    args = ap.parse_args()
    results = []
    for name, url in REST:
        results.append(probe_rest(name, url))
        await asyncio.sleep(1.0)  # serialized, spaced — never parallel fetches
    for name, url, sub in WS:
        results.append(await probe_ws(name, url, sub))
        await asyncio.sleep(1.0)
    ok = sum(1 for r in results if r["ok"])
    summary = {"probes": results, "ok": ok, "total": len(results)}
    print(f"SUMMARY: {ok}/{len(results)} probes OK", flush=True)
    print("JSON-BEGIN", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("JSON-END", flush=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
