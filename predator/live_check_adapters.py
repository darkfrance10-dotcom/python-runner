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
        try:
            count = 0
            async with asyncio.timeout(15):
                async for ev in adapter.stream("BTCUSDT"):
                    count += 1
                    print(f"LIVE {label}: OK 1st event {type(ev).__name__} {str(ev)[:160]}", flush=True)
                    break
            if count == 0:
                ok = False
                print(f"LIVE {label}: FAILED no event in 15s", flush=True)
        except Exception as e:
            ok = False
            print(f"LIVE {label}: FAILED {type(e).__name__}: {str(e)[:160]}", flush=True)
        await asyncio.sleep(1)

    print(f"LIVE SUMMARY: {'ALL OK' if ok else 'FAILURES (see above)'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    asyncio.run(main())
