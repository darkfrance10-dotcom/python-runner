"""CLI glue for `backtest` and `research`. Uses recorded JSONL data (--file) or the synthetic market (clearly labelled)."""
from __future__ import annotations
import json
from ..config import Config
from ..data.recorder import replay
from ..data.synthetic import SyntheticMarket
from .runner import run_events, report
from . import validation as V


def _source(a, venues, symbols, **kw):
    if a.file: return (lambda: replay(a.file)), "RECORDED DATA: " + a.file
    return (lambda: SyntheticMarket(duration_s=a.hours * 3600, seed=a.seed, symbols=symbols, venues=venues, **kw).events()), "SYNTHETIC DATA (planted-effect simulator; NOT evidence about real markets)"


def run_backtest_cmd(a):
    symbols = tuple(s.strip() for s in a.symbols.split(",")); cfg = Config.from_env(load_dotenv_file=False).with_(symbols=symbols, venues=("binance",), telegram_token="")
    factory, label = _source(a, ("binance",), symbols, edge=a.edge)
    t0 = 1_700_000_000.0; T = a.hours * 3600
    segs = [(t0, t0 + 0.5 * T, "train"), (t0 + 0.5 * T, t0 + 0.7 * T, "validation"), (t0 + 0.7 * T, t0 + T + 10, "oos")]
    eng = run_events(cfg, factory(), segs); rep = report(eng, segs); out = {"data": label, "segments_definition": "train=learn only (no trading); validation=reported, tuning allowed; oos=frozen",
                                                                          "report": rep}
    oos = [t for t in eng.trade_log if t["segment"] == "oos"]
    out["monte_carlo_oos"] = V.monte_carlo(oos, cfg.initial_capital); out["sign_flip_test_oos"] = V.sign_flip_test(oos)
    if a.full:
        out["cost_sensitivity"] = V.cost_sensitivity(cfg, factory, segs)
        from ..research.features import FEATURE_GROUPS
        out["ablation"] = V.ablation(cfg, factory, segs, ["book", "flow", "hawkes", "crossvenue"])
    s = json.dumps(out, indent=1, default=str)
    if a.out: open(a.out, "w").write(s)
    print(s); return 0


def run_research_cmd(a):
    from ..research.hypotheses import build_dataset, run_all
    cfg = Config.from_env(load_dotenv_file=False).with_(symbols=("BTCUSDT",), venues=("binance", "bybit"), telegram_token="")
    kw = dict(edge=0.0) if getattr(a, "null", False) else dict(edge=0.5, h2=1.0, vac=1.0, h3_lag_s=5.0, flip=1.0)
    factory, label = _source(a, ("binance", "bybit"), ("BTCUSDT",), **kw)
    label += " | planted effects: " + ("NONE (null control)" if getattr(a, "null", False) else json.dumps(kw))
    ds = build_dataset(cfg, factory()); res = {"data": label, "rows": int(len(ds["y"])), "hypotheses": run_all(ds)}
    s = json.dumps(res, indent=1, default=str)
    if a.out: open(a.out, "w").write(s)
    print(s); return 0
