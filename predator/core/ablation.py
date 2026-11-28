"""Out-of-sample ablation of the LPI feature sets (Stage 2, Part 3).

Protocol (deterministic, SYNTHETIC data — the generator plants a flow->price
signal, so these numbers measure whether the plumbing can LEARN that signal,
nothing about real markets):
- Train phase: one LPI steps through ``synthetic(train_seed, n)`` with
  learning ON (labels mature after ``horizon`` ticks).
- Freeze: ``learn = False``, pending cleared, resolved cleared.
- Test phase: the frozen LPI steps through ``synthetic(test_seed, n)``
  (unseen seed) and every matured label is scored.
- Primary metric: Brier skill vs the empirical base rate on the test phase
  (``brier_skill``), reported separately for the RAW and the CALIBRATED
  probabilities. PnL is NOT the decision metric here — the backtest PnL is
  contaminated by 3x-leverage compounding on a planted edge.
- Control: the frozen trained model scored on ``signal=0`` data (no planted
  edge). Skill should be ~0 there — if the model "finds" skill on pure
  noise, the harness itself is leaking.

Configs ablated: base (4 v0 features), +hawkes, +cusum, +both.
Keep/reject rule (decided before seeing numbers): a feature is KEPT only if
its OOS calibrated Brier skill beats the base config's by more than 0.01;
otherwise it is REJECTED (code stays, default stays OFF, evidence recorded).

Measured 28 Nov 2026 (n=40k train / 40k test, synthetic, resolved capped
at the last 5000 labels of each phase — see AUDIT.md Stage 2):
- base +0.1185, +hawkes +0.1334 (margin +0.0149 -> KEEP, default ON),
  +cusum +0.1238 (margin +0.0053 -> REJECT), +both +0.1422 (cusum
  incremental over +hawkes +0.0088 -> still REJECT).
- Calibration helps OOS in all 4 configs (skill_cal - skill_raw ~ +0.04).
- Control (frozen model on signal=0 data): skill_cal -0.13..-0.16, i.e. no
  edge invented on noise (negative = the confident model loses to the base
  rate where there is no signal, which is the correct signature).
"""
from .lpi import LPI
from .replay import synthetic

CONFIGS = {
    # Flags are explicit: LPI defaults to use_hawkes=True (kept feature),
    # so the "base" ablation row must turn it OFF to measure the true
    # 4-feature baseline. (A run with implicit defaults mislabeled base as
    # base+hawkes — caught when base and +hawkes printed identical rows.)
    "base": {"use_hawkes": False, "use_cusum": False},
    "+hawkes": {"use_hawkes": True, "use_cusum": False},
    "+cusum": {"use_hawkes": False, "use_cusum": True},
    "+both": {"use_hawkes": True, "use_cusum": True},
}


def _score(lpi, ticks):
    # Each scored phase starts with an empty pending queue: labels in flight
    # belong to the previous stream (its ticks end near ts=n while the next
    # stream restarts at ts=0, so stale entries would never mature and the
    # phase would score zero labels — found by the debug run, control=None).
    lpi.pending.clear()
    lpi.resolved.clear()
    for t in ticks:
        lpi.step(t)
    return lpi.brier_skill()


def ablate(n=40000, train_seed=1, test_seed=2, configs=None):
    """Returns a list of per-config OOS dicts (train seed, test seed, control)."""
    configs = configs or CONFIGS
    rows = []
    for name, flags in configs.items():
        lpi = LPI(30, **flags)
        for t in synthetic(train_seed, n):
            lpi.step(t)
        train_skill = lpi.brier_skill()
        lpi.learn = False
        lpi.pending.clear()
        test = _score(lpi, synthetic(test_seed, n))
        control = _score(lpi, synthetic(3, n, signal=0.0))
        rows.append({"config": name, "n_train": n, "n_test": n,
                     "train_skill_cal": train_skill["skill_cal"] if train_skill else None,
                     "test": test, "control": control})
    return rows


def format_table(rows):
    lines = ["config | test n | base_rate | brier_raw | brier_cal | skill_raw | skill_cal | control skill_cal",
             "---|---|---|---|---|---|---|---"]
    for r in rows:
        t, c = r["test"], r["control"]
        lines.append(
            f"{r['config']} | {t['n']} | {t['base_rate']:.3f} | {t['brier_raw']:.4f} | "
            f"{t['brier_cal']:.4f} | {t['skill_raw']:+.4f} | {t['skill_cal']:+.4f} | "
            f"{c['skill_cal']:+.4f}" if c else f"{r['config']} | no control")
    return "\n".join(lines)
