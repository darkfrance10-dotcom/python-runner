"""Replays Events through the SAME TradingEngine used live (paper executor, event clock)."""
import tempfile
from engine.portfolio import Portfolio
from risk.risk_manager import RiskManager, RiskLimits
from engine.trading_engine import TradingEngine
from intelligence.signal_engine import DecisionParams
from backtesting.performance import full_report


def build(initial=1000.0, params=None, limits=None, symbols=("BTCUSDT",), regime_min_samples=300, executor=None, horizons=(60, 300)):
    pf = Portfolio(initial, ":memory:")
    rk = RiskManager(limits or RiskLimits())
    return TradingEngine(pf, rk, symbols, params=params or DecisionParams(), regime_min_samples=regime_min_samples,
                         model_dir=tempfile.mkdtemp(), executor=executor, horizons=horizons)


def run_backtest(events, warmup_s=0.0, **kw):
    """Entries are blocked for the first `warmup_s` of event time (models learn, nothing trades)."""
    eng = build(**kw)
    events = list(events)
    t0 = events[0].ts if events else 0
    eng.risk.paused = warmup_s > 0
    for ev in events:
        if eng.risk.paused and warmup_s > 0 and ev.ts - t0 >= warmup_s:
            eng.risk.paused = False
        eng.on_event(ev)
    return eng, report(eng, t0 + warmup_s)


def report(eng, since):
    curve = [c for c in eng.curve if c[0] >= since]
    return full_report(curve, eng.trades(since), curve[0][1] if curve else eng.pf.initial)
