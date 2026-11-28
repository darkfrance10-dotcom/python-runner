#!/usr/bin/env python3
"""Live adapter check (diagnostic, like probe_binance.py): validate the v2
data-layer adapters against REAL exchange payloads from this host.

Read-only, no secrets, serialized calls. Exits 0 only if every OKX REST
method parses a real response (the primary perps source); Bybit REST is
expected to soft-fail with 403 from US runners (probe 28 Nov 2026) and
Bybit/OKX WS just need one real message each.
Usage: python live_check_adapters.py
"""
import asyncio
import sys


async def raw_ws_probe(adapter, symbol: str) -> None:
    """Connect raw, send the adapter's own subscribe payload, print frames.

    Distinguishes 'subscribe rejected' (error frame) from 'silent socket'.
    """
    import json as _json
    import websockets

    url = adapter.ws_url
    if adapter.name == "bybit":
        sub = {"op": "subscribe", "args": [
            f"publicTrade.{symbol}", f"orderbook.1.{symbol}",
            f"tickers.{symbol}"]}
    else:
        inst = adapter.to_exchange_symbol(symbol)
        sub = {"op": "subscribe", "args": [
            {"channel": c, "instId": inst} for c in
            ("trades", "books5", "tickers", "funding-rate",
             "open-interest", "mark-price")]}
        sub["args"].append({"channel": "liquidation-orders", "instType": "SWAP"})
    try:
        async with asyncio.timeout(12):
            async with websockets.connect(url, open_timeout=10) as ws:
                await ws.send(_json.dumps(sub))
                for i in range(3):
                    raw = await asyncio.wait_for(ws.recv(), timeout=10)
                    print(f"RAW {adapter.name}: frame {i}: {str(raw)[:300]}", flush=True)
    except Exception as e:
        print(f"RAW {adapter.name}: {type(e).__name__}: {str(e)[:200]}", flush=True)


async def main():
    from data.adapters.okx import OkxAdapter
    from data.adapters.bybit import BybitAdapter
    from data.adapters.base import AdapterUnavailable

    ok = True
    okx = OkxAdapter(["BTCUSDT"])
    for label, coro in [
        ("OKX funding", okx.get_funding("BTCUSDT")),
        ("OKX open interest", okx.get_open_interest("BTCUSDT")),
        ("OKX mark price", okx.get_mark_price("BTCUSDT")),
        ("OKX klines", okx.get_klines("BTCUSDT", limit=2)),
    ]:
        try:
            r = await coro
            print(f"LIVE {label}: OK -> {str(r)[:160]}", flush=True)
        except Exception as e:
            ok = False
            print(f"LIVE {label}: FAILED {type(e).__name__}: {str(e)[:160]}", flush=True)
        await asyncio.sleep(1)

    bybit = BybitAdapter(["BTCUSDT"])
    try:
        await bybit.get_funding("BTCUSDT")
        print("LIVE Bybit funding: UNEXPECTED SUCCESS (REST reachable here)", flush=True)
    except AdapterUnavailable as e:
        print(f"LIVE Bybit funding: soft-fail as expected: {str(e)[:120]}", flush=True)
    await asyncio.sleep(1)

    for label, adapter in (("OKX WS", okx), ("Bybit WS", bybit)):
        done = False
        for attempt in (1, 2):  # one retry: public WS handshakes flake transiently
            try:
                async with asyncio.timeout(15):
                    async for ev in adapter.stream("BTCUSDT"):
                        print(f"LIVE {label}: OK 1st event {type(ev).__name__} {str(ev)[:160]}", flush=True)
                        done = True
                        break
                if done:
                    break
                print(f"LIVE {label}: attempt {attempt}: no event in 15s", flush=True)
            except Exception as e:
                print(f"LIVE {label}: attempt {attempt} FAILED {type(e).__name__}: {str(e)[:160]}", flush=True)
            await asyncio.sleep(2)
        if not done:
            ok = False
            print(f"LIVE {label}: FAILED after 2 attempts", flush=True)
            # Raw diagnostic: is the subscribe itself rejected, or is the
            # connection just silent? Print the first raw frames verbatim.
            await raw_ws_probe(adapter, "BTCUSDT")
        await asyncio.sleep(1)

    print(f"LIVE SUMMARY: {'ALL OK' if ok else 'FAILURES (see above)'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    asyncio.run(main())
