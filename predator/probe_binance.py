#!/usr/bin/env python3
"""Diagnostic réseau : quels endpoints Binance répondent depuis ce runner ?
Usage : python probe_binance.py (aucun secret requis, lecture seule).
Affiche le code HTTP de chaque REST et le statut de chaque WebSocket.
"""
import asyncio
import json
import urllib.request

REST = [
    ("spot binance.com", "https://api.binance.com/api/v3/ping"),
    ("spot binance.us", "https://api.binance.us/api/v3/ping"),
    ("futures fapi", "https://fapi.binance.com/fapi/v1/ping"),
    ("vision data-api", "https://data-api.binance.vision/api/v3/ping"),
]

WS = [
    ("spot stream.binance.com", "wss://stream.binance.com:9443/stream?streams=btcusdt@aggTrade"),
    ("spot stream.binance.us", "wss://stream.binance.us:9443/stream?streams=btcusdt@aggTrade"),
    ("spot data-stream.binance.vision", "wss://data-stream.binance.vision/stream?streams=btcusdt@aggTrade"),
    ("futures fstream.binance.com", "wss://fstream.binance.com/stream?streams=btcusdt@markPrice@1s"),
]


def probe_rest(name, url):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "probe/1.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            print(f"REST {name}: HTTP {r.status} {r.read()[:80]!r}")
    except Exception as e:
        print(f"REST {name}: ERREUR {type(e).__name__}: {e}")


async def probe_ws(name, url):
    import websockets
    try:
        async with websockets.connect(url, open_timeout=10) as ws:
            raw = await asyncio.wait_for(ws.recv(), timeout=10)
            d = json.loads(raw)
            print(f"WS {name}: OK, 1er message stream={d.get('stream')} event={d.get('data', {}).get('e')}")
    except Exception as e:
        status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
        print(f"WS {name}: ERREUR {type(e).__name__} status={status}: {str(e)[:160]}")


async def main():
    for name, url in REST:
        probe_rest(name, url)
    for name, url in WS:
        await probe_ws(name, url)


if __name__ == "__main__":
    asyncio.run(main())
