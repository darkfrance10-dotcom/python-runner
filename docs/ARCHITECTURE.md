# Architecture
```
exchanges (WS+REST) -> adapters (own sequenced L2 books) -> FeedSupervisor (reconnect, heartbeat, dup/gap/stale accounting, recorder)
  -> normalized events (dict: trade/book/mark/oi/liq/gap) -> PredatorEngine.on_event (deterministic; time = event time)
       FeatureEngine per (venue,symbol) -> agents -> HUNTER tier -> ARBITER -> SURVIVOR veto/size -> EXECUTION plan -> SimExchange (paper)
       position manager (entry timeout, bracket stop+target, max-hold exit) -> Store (SQLite, background writer) -> state.json -> Telegram / dashboard
```
* **Determinism**: the core never reads the wall clock (live mode adds `advance(now)` only for stale-feed detection). Replay of the same events gives identical results (tested).
* **Separation**: research code (`research/`, `backtest/`) vs production path (`engine`, `exec`, `risk`, `data`). The backtester runs the *same* engine.
* **SURVIVOR** imports nothing from agents/models; all entries pass through `Survivor.check`; it can pause, flatten and halt; every decision is hash-chained in an audit log.
* **Data integrity**: books are exposed only when fully synchronized (Binance U/u/pu rule, Bybit u+1, OKX prevSeqId + CRC32). Gaps invalidate the book; nothing is interpolated.
* **No live execution code exists.** Order objects only exist inside `exec/sim.py`.
* Persistence never blocks the loop (queue + writer thread); if the live queue overflows, data is flagged as dropped and the symbol is paused (never silently lost).
