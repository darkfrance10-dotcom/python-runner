"""Out-of-sample ablation of the Stage 3 multi-horizon engine (Part 7).

Protocol (deterministic, SYNTHETIC data — the generator plants a flow->price
signal, so these numbers measure whether the plumbing can LEARN that signal
at each horizon, nothing about real markets):
- Train phase: one MultiHorizonLPI steps through the train stream with
  learning ON (labels mature after each head's OWN horizon).
- Freeze: ``learn = False``, pending + resolved cleared per head.
- Test phase: the frozen engine steps through the unseen test seed; every
  matured label is scored per horizon.
- Primary metric: Brier skill vs the empirical base rate on the test phase
  (``brier_skill``), reported separately for the RAW and the CALIBRATED
  probabilities, per horizon. The base rate is reported alongside: on a
  trending window a no-signal model scores negative skill mechanically
  (predicting ~0.5 when the window's base rate is 0.30 loses to the base
  rate) — the base rate is the context that makes a negative number
  interpretable instead of alarming.
- Control: the frozen engine on signal=0 data (no planted edge).

Configs ablated: base (4+hawkes features, no perps) vs +perps (the 4 perps
features appended). Keep rule decided BEFORE seeing numbers (same 0.01 bar
as Stage 2): the perps group is KEPT only if its OOS calibrated Brier skill
beats the base config's by more than 0.01 on at least one horizon WITHOUT
being worse by more than 0.01 on any other; otherwise REJECTED (code stays,
default stays OFF, evidence recorded).

Also runs the forced-flow validation (``core/forced_flow.py``) and prints
its decision table.

Run: ``python -m core.ablation3 [--n 20000]`` from inside ``predator/``.
"""
import argparse
import sys

from .forced_flow import validate as validate_forced_flow
from .horizons import HORIZONS, MultiHorizonLPI
from .replay import synthetic, synthetic_with_perps


def _score(mh, ticks, perps_stream=False):
    for head in mh.heads.values():
        head.pending.clear()
        head.resolved.clear()
    if perps_stream:
        for t, d in ticks:
            mh.step(t, perps_dict=d)
    else:
        for t in ticks:
            mh.step(t)
    return mh.skill_table()


def ablate_mh(n=20000, train_seed=1, test_seed=2, use_perps=False,
              perps_signal=0.0004, warmup_labels=500, horizons=None):
    """Returns {horizon_name: {test, control}} for one config."""
    mh = MultiHorizonLPI("BTCUSDT", warmup_labels=warmup_labels,
                         use_perps=use_perps, horizons=horizons)
    gen = synthetic_with_perps if use_perps else synthetic
    kw = {"perps_signal": perps_signal} if use_perps else {}
    if use_perps:
        for t, d in gen(train_seed, n, **kw):
            mh.step(t, perps_dict=d)
    else:
        for t in gen(train_seed, n):
            mh.step(t)
    mh.freeze()
    if use_perps:
        test = _score(mh, gen(test_seed, n, **kw), perps_stream=True)
        control = _score(mh, gen(3, n, signal=0.0, perps_signal=0.0),
                         perps_stream=True)
    else:
        test = _score(mh, gen(test_seed, n))
        control = _score(mh, gen(3, n, signal=0.0))
    return {"use_perps": use_perps, "n": n, "test": test, "control": control}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--train-seed", type=int, default=1)
    ap.add_argument("--test-seed", type=int, default=2)
    args = ap.parse_args(argv)
    print(f"Stage 3 multi-horizon ablation (SYNTHETIC, n={args.n}, "
          f"train seed {args.train_seed} / test seed {args.test_seed})")
    base = ablate_mh(n=args.n, train_seed=args.train_seed,
                     test_seed=args.test_seed, use_perps=False)
    perps = ablate_mh(n=args.n, train_seed=args.train_seed,
                      test_seed=args.test_seed, use_perps=True)
    for label, res in (("base (no perps)", base), ("+perps", perps)):
        print(f"\n== {label} ==")
        print("horizon | test n | base_rate | skill_raw | skill_cal | control skill_cal | monitor")
        for name in HORIZONS:
            t, c = res["test"][name], res["control"][name]
            br = f"{t['base_rate']:.3f}" if t["base_rate"] is not None else " n/a"
            sr = f"{t['skill_raw']:+.4f}" if t["skill_raw"] is not None else "  n/a "
            sc = f"{t['skill_cal']:+.4f}" if t["skill_cal"] is not None else "  n/a "
            cc = f"{c['skill_cal']:+.4f}" if c["skill_cal"] is not None else "  n/a "
            print(f"{name:11s} | {t['n']:6d} | {br} | {sr} | {sc} | {cc} | {t['monitor']['status']}")
    print("\n== forced-flow validation (SYNTHETIC) ==")
    for row in validate_forced_flow(n=8000):
        f, p = row["forced"], row["prior"]
        ps = p["test"]["skill_cal"] if p["test"] else None
        ps_s = f"{ps:+.4f}" if ps is not None else "  n/a "
        print(f"{row['scenario']:12s} forced skill={f['skill_down']:+.4f} "
              f"conf={f['confidence']} tradeable_alone={f['tradeable_alone']} | "
              f"learned-prior OOS skill_cal={ps_s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
