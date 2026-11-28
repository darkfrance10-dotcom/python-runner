"""Robustness tools: walk-forward (train = learn-only, test = measured), Monte Carlo, deflated Sharpe, parameter sweeps."""
import math, random
from statistics import NormalDist
from backtesting.backtest_engine import build, report

N = NormalDist()


def walk_forward(events, n_folds=3, min_train_frac=0.4, embargo_s=600, **build_kw):
    """Expanding-window forward test. Each fold: fresh engine learns on [0, t_i) with entries disabled,
    then the SAME engine is evaluated on [t_i + embargo, t_{i+1}). Online learners never see test labels early,
    and the embargo lets train-period predictions resolve before any trade is allowed."""
    events = list(events)
    t0, t1 = events[0].ts, events[-1].ts
    cuts = [t0 + (t1 - t0) * (min_train_frac + (1 - min_train_frac) * i / n_folds) for i in range(n_folds + 1)]
    folds = []
    for i in range(n_folds):
        a, b = cuts[i], cuts[i + 1]
        eng = build(**build_kw)
        eng.risk.paused = True
        start_eval = a + embargo_s
        for ev in events:
            if ev.ts >= b:
                break
            if eng.risk.paused and ev.ts >= start_eval:
                eng.risk.paused = False
            eng.on_event(ev)
        folds.append({"fold": i, "test_from": start_eval, "test_to": b, **report(eng, start_eval)})
    return folds


def monte_carlo(pnls, n=2000, initial=1000.0, ruin_frac=0.3, seed=0):
    """Bootstrap trade order/selection. Describes dispersion of outcomes GIVEN the observed trade distribution."""
    if len(pnls) < 5:
        return None
    rng, fin, dds, ruin = random.Random(seed), [], [], 0
    for _ in range(n):
        eq, peak, mdd = initial, initial, 0.0
        for _ in pnls:
            eq += rng.choice(pnls); peak = max(peak, eq); mdd = max(mdd, (peak - eq) / peak)
        fin.append(eq - initial); dds.append(mdd); ruin += mdd >= ruin_frac
    fin.sort(); dds.sort()
    q = lambda a, p: a[int(p * (len(a) - 1))]
    return {"pnl_p5": q(fin, .05), "pnl_p50": q(fin, .5), "pnl_p95": q(fin, .95), "p_loss": sum(x < 0 for x in fin) / n,
            "mdd_p50": q(dds, .5), "mdd_p95": q(dds, .95), "p_ruin": ruin / n}


def probabilistic_sharpe(sr, n, skew=0.0, kurt=3.0, bench=0.0):
    den = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    return N.cdf((sr - bench) * math.sqrt(n - 1) / den)


def deflated_sharpe(sr, n, n_trials, sr_std, skew=0.0, kurt=3.0):
    """Bailey & Lopez de Prado: Sharpe corrected for the number of configurations tried (selection bias)."""
    g = 0.5772156649
    bench = sr_std * ((1 - g) * N.inv_cdf(1 - 1 / n_trials) + g * N.inv_cdf(1 - 1 / (n_trials * math.e))) if n_trials > 1 else 0.0
    return probabilistic_sharpe(sr, n, skew, kurt, bench)


def sweep(run_fn, variants):
    """Parameter sensitivity / ablation: run_fn(params_dict) -> metrics dict. Record ALL variants tried (for deflation)."""
    return {name: run_fn(p) for name, p in variants.items()}
