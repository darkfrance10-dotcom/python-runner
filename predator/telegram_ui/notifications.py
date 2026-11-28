"""Notifier: engine never waits on Telegram. Messages are queued and retried with backoff when Telegram is down."""
import asyncio, logging
from collections import deque

log = logging.getLogger("predator.notify")


class Notifier:
    def __init__(self, maxlen=500):
        self.buf = deque(maxlen=maxlen)     # oldest dropped when overflowing
        self.ev = asyncio.Event()
        self.sent = self.failed = 0

    def put(self, text):
        self.buf.append(text)
        self.ev.set()

    async def run(self, send):
        backoff = 1
        while True:
            if not self.buf:
                self.ev.clear()
                await self.ev.wait()
            msg = self.buf.popleft()
            try:
                await send(msg)
                self.sent += 1
                backoff = 1
            except asyncio.CancelledError:
                self.buf.appendleft(msg)
                raise
            except Exception as e:
                self.failed += 1
                self.buf.appendleft(msg)       # keep order, retry
                log.warning("telegram send failed (%s); %d queued", type(e).__name__, len(self.buf))
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)


def fmt_open(sym, ent, d, fill_px, qty, fees, slip, equity, stop_px, tp_px):
    e = d.ensemble
    risk_usd = qty * fill_px * d.stop_bps / 1e4
    return (f"SIMULATED TRADE OPENED\n{sym} | LONG (spot)\n"
            f"Signal price: {ent:,.2f} | Simulated fill: {fill_px:,.2f}\nSize: {qty:.6f} (${qty * fill_px:,.2f})\n"
            f"Costs: fees ${fees:.3f}, slippage ${slip:.3f}\n"
            f"Why: {', '.join(e.get('models', []))} agree; p_up {e.get('p_up', 0):.0%} vs p_down {e.get('p_down', 0):.0%}, "
            f"regime {d.regime}\nExpected: +{e.get('exp_ret_bps', 0):.1f} bps gross; TP {tp_px:,.2f} / SL {stop_px:,.2f}\n"
            f"Risk: ${risk_usd:.2f} to stop ({risk_usd / equity:.2%} of equity). Probabilities are estimates, not certainty.")


def fmt_close(sym, avg_exit, net, fees, slip, reason, entry_px, held_s):
    return (f"SIMULATED TRADE CLOSED ({reason})\n{sym} | LONG\nEntry {entry_px:,.2f} -> Exit {avg_exit:,.2f} (held {held_s / 60:.1f} min)\n"
            f"Net P&L: ${net:,.2f} (after fees)\nFees: ${fees:.3f} | Slippage: ${slip:.3f}")
