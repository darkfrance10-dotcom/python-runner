# Known limitations and status matrix
| Area | Status |
|---|---|
| Sequenced L2 books Binance/Bybit/OKX | Implemented + unit-tested vs documented formats; **live feed untested** (no exchange access in build sandbox) |
| OKX contract sizes (ctVal) | Assumed BTC 0.01 / ETH 0.1 / SOL 1; verify via `/api/v5/public/instruments` |
| Bybit `allLiquidation` topic, OKX channels | Implemented from documentation; unverified live |
| Execution simulator | Implemented + tested. Queue model is conservative-simple (cancels not credited beyond min(queue, level size)); sub-second book resolution only |
| Labels | Resolved at 1 s bar resolution (intrabar barrier touches can be missed/ordered by last move) |
| Forecaster | Implemented, validated only on synthetic data. Statistical power is the bottleneck: weak true edges need hours-to-days of data before promotion |
| Pooled cross-symbol model | Tried, performed worse; disabled (`pooled_model=False`) |
| Gradient boosting member | Experimental, off by default |
| DeepLOB/TCN/Transformer, optimal transport, game theory, EVT, cointegration | **Unavailable** |
| MACRO | Limited: no news/macro feed; user CSV calendar only |
| Telegram | Implemented; tested with a fake transport only |
| Dashboard | Implemented; not rendered/tested in sandbox (data layer is plain Python) |
| Prop-firm engine | Generic templates only; **verify each firm's current rules and whether automation is allowed** |
| Win-rate aspiration (90%) | **Not achieved**; not forced. Edge cases of tiny samples dominate reported win rates |
| Profitability | **Not demonstrated on real data.** Synthetic results show mechanics only. $1000 capital + taker/maker fees leaves little room: the system is expected to be inactive most of the time |
| Latency anomaly | See TESTING.md: unexplained |
| Live trading | Not implemented, blocked by design |
