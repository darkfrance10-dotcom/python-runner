# Agents (deterministic, structured outputs, no LLM in the latency path)
| Agent | Responsibility | Key outputs | Failure handling |
|---|---|---|---|
| RADAR | surveillance of anomalies | activity, anomaly list (trade burst, spread blowout, liquidity vacuum, liquidation cascade, toxic flow, vol expansion) | critical: failure => WAIT |
| FLOW | trade/order-flow intelligence | direction, confidence, VPIN, OFI z, Hawkes branching; self-measured 30 s hit-rate | critical |
| LIQUIDITY | book intelligence | spread, depth ratio, impact bps for intended notional, vacuum flag, ok flag | critical |
| QUANT | statistics | HMM regime (CALM/NORMAL/ACTIVE), CUSUM change-point, vol forecast, Kyle lambda, cross-venue lead | critical |
| MACRO | external context (LIMITED) | funding/premium, funding-settlement window, event-calendar blackout from `config/events.csv`; **no news/macro feed is connected** | non-critical |
| MEMORY | historical analogues | k-NN outcome stats in similar feature/regime states | non-critical |
| PREDICTOR | calibrated probabilities | P(up barrier first), P(down), P(flat), uncertainty, reliability, model version | critical |
| HUNTER | opportunity scoring | tier OBSERVED/POTENTIAL/HIGH_QUALITY/EXECUTABLE/REJECTED, EV (bps) after fees/slippage/adverse selection, lower-confidence-bound EV, OQI (experimental score) | failure => WAIT |
| EXECUTION | plan | passive post-only entry at touch, stop/target brackets, timeouts, lot rounding | — |
| ARBITER | final decision | TRADE/WAIT + reasons; cooldown; critical-agent check | — |
| SURVIVOR | independent risk authority | veto, sizing, pause/halt/flatten, audit log | cannot be bypassed |
Per-agent calls / failures / latency are exposed in `snapshot()["agents"]` and the dashboard.
