"""Collinearity-capable online learners (Stage 10, Part 12).

Stage 3 rejected the perps features NOT because they are unpredictive —
batch logistic regression gains +0.07 test skill on the same pairs and
every perps feature correlates |0.34|-|0.49| with the h=30 label — but
because the online learner cannot exploit 9 highly collinear features
(funding/divergence corr -0.93, funding/liq +0.81): even retuned
(flat lr 0.005, L2 0.01) it plateaus at +0.21 while the 5-feature base
head reaches +0.27 (AUDIT.md Stage 3). Stage 10's deferred item was:
build a collinearity-capable online learner first, benchmark it against
the current learner OOS, and keep it only if it wins.

Two candidates, both drop-in replacements for ``OnlineLogit`` (same
``p(x)`` / ``update(x, y)`` interface, stdlib only, no new dependency):

- ``RidgeOnlineLogit``: the same SGD logit with a much stronger L2
  penalty (ridge). Strong shrinkage is the textbook first answer to
  collinearity: it bounds the weight norm so two near-duplicate features
  split the weight instead of diverging in opposite directions.
- ``WhitenedOnlineLogit``: per-feature EWMA mean/variance whitening
  (decorrelation on the diagonal — a full covariance inverse is too
  heavy per tick and unstable online) followed by the same ridge SGD.
  Whitening puts funding (scale 1e-4, varies 1e-3) and divergence (bps)
  on a common scale before the update, so one feature cannot dominate
  the gradient by scale alone.

Keep/reject rule (decided before seeing numbers, same 0.01 bar as
Stages 2-3): a candidate is KEPT only if its OOS Brier skill on the
held-out pairs beats the baseline online learner's by more than 0.01;
otherwise REJECTED. All numbers below are SYNTHETIC (deterministic
generator, planted edge) unless stated otherwise.
"""
import math


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def brier_skill(pairs):
    """Brier skill vs the empirical base rate for [(p, y)] pairs.

    Returns {"n", "base_rate", "brier", "brier_base", "skill"} or None
    when fewer than 30 pairs are given. Skill > 0 beats the base rate.
    """
    if len(pairs) < 30:
        return None
    n = len(pairs)
    ybar = sum(y for _, y in pairs) / n
    br = sum((p - y) ** 2 for p, y in pairs) / n
    br_base = sum((ybar - y) ** 2 for _, y in pairs) / n
    return {"n": n, "base_rate": ybar, "brier": br, "brier_base": br_base,
            "skill": (1.0 - br / br_base) if br_base > 0 else 0.0}


class RidgeOnlineLogit:
    """Online logistic regression with a strong L2 (ridge) penalty.

    Identical update to ``core.lpi.OnlineLogit`` except the L2 term is
    the load-bearing parameter (default 0.1, vs 1e-4 / 0.01 in the
    production heads) and the learning rate is flat (no warm-up schedule
    — a schedule would confound the benchmark: the question is whether
    shrinkage helps on collinear features, not whether a hot start
    helps). ``fit_intercept`` is kept for parity with the base learner.
    """

    def __init__(self, k, lr=0.005, l2=0.1, fit_intercept=True):
        self.k = int(k)
        self.w = [0.0] * k
        self.b = 0.0
        self.lr = float(lr)
        self.l2 = float(l2)
        self.fit_intercept = bool(fit_intercept)
        self.n_updates = 0

    def p(self, x):
        s = self.b + sum(w * v for w, v in zip(self.w, x))
        return _sigmoid(s)

    def update(self, x, y):
        g = self.p(x) - float(y)
        lr = self.lr
        self.w = [w - lr * (g * v + self.l2 * w)
                  for w, v in zip(self.w, x)]
        if self.fit_intercept:
            self.b -= lr * g
        self.n_updates += 1


class WhitenedOnlineLogit:
    """Diagonal-whitened online logit with ridge shrinkage.

    Each feature keeps an EWMA mean/variance (``a=0.01``, the same
    decay as ``EWZ``); the update sees ``z = (x - m) / sd`` clipped to
    [-5, 5] instead of the raw ``x``. On collinear inputs this does two
    things the plain learner cannot: (1) it removes the scale advantage
    of the largest-variance feature, and (2) because whitened features
    have unit variance, the ridge penalty treats every direction
    equally instead of penalising the small-scale feature hardest.
    The whitening statistics are learned from the TRAIN stream only in
    the benchmark (frozen at test time) — adapting them on test labels
    would be online adaptation, not OOS scoring.
    """

    def __init__(self, k, lr=0.005, l2=0.01, a=0.01, fit_intercept=True):
        self.k = int(k)
        self.a = float(a)
        self.m = [0.0] * k
        self.v = [1.0] * k
        self.n = 0
        self.frozen = False
        self.model = RidgeOnlineLogit(k, lr=lr, l2=l2,
                                      fit_intercept=fit_intercept)

    def _whiten(self, x):
        out = []
        for xi, mi, vi in zip(x, self.m, self.v):
            z = (xi - mi) / math.sqrt(vi + 1e-12)
            out.append(max(-5.0, min(5.0, z)))
        return out

    def _adapt_stats(self, x):
        self.n += 1
        if self.n == 1:
            self.m = list(x)
            self.v = [max(xi * xi, 1e-12) for xi in x]
            return
        for i, xi in enumerate(x):
            d = xi - self.m[i]
            self.m[i] += self.a * d
            self.v[i] = (1 - self.a) * (self.v[i] + self.a * d * d)

    def p(self, x):
        return self.model.p(self._whiten(x))

    def update(self, x, y):
        if not self.frozen:
            self._adapt_stats(x)
        self.model.update(self._whiten(x), y)

    def freeze(self):
        """Freeze the whitening statistics (test phase)."""
        self.frozen = True

    @property
    def w(self):
        return self.model.w

    @property
    def n_updates(self):
        return self.model.n_updates


def _train_score(learner, train_pairs, test_pairs):
    """Train ``learner`` on train pairs (in order), score frozen on test.

    Returns the test-phase Brier-skill dict. ``learner`` must expose
    ``p(x)`` / ``update(x, y)`` and, if it has one, ``freeze()``.
    """
    for x, y in train_pairs:
        learner.update(x, y)
    if hasattr(learner, "freeze"):
        learner.freeze()
    scored = [(learner.p(x), y) for x, y in test_pairs]
    return brier_skill(scored)


def benchmark_learners(train_pairs, test_pairs, lr=0.005):
    """Benchmark the baseline vs the two collinearity candidates OOS.

    Baseline = ``OnlineLogit`` with the Stage 3 perps-head config
    (flat lr, L2 0.01). Candidates = ridge (L2 0.1) and whitened ridge
    (L2 0.01 + diagonal whitening). All three train on the same
    ``train_pairs`` and are scored frozen on the same ``test_pairs``.

    Returns {"baseline", "ridge", "whitened", "margins",
    "verdict", "best"} where verdict is "keep:<name>" only when the
    best candidate beats the baseline by more than 0.01, else
    "reject: no candidate clears the 0.01 bar". The verdict is a
    recommendation on the measured pairs, not a production change.
    """
    from .lpi import OnlineLogit

    if not train_pairs or not test_pairs:
        raise ValueError("benchmark_learners needs non-empty train/test pairs")
    k = len(train_pairs[0][0])
    base = _train_score(OnlineLogit(k, lr=lr, l2=0.01, lr_warm=lr),
                        train_pairs, test_pairs)
    ridge = _train_score(RidgeOnlineLogit(k, lr=lr, l2=0.1),
                         train_pairs, test_pairs)
    whitened = _train_score(WhitenedOnlineLogit(k, lr=lr, l2=0.01),
                            train_pairs, test_pairs)
    out = {"baseline": base, "ridge": ridge, "whitened": whitened}
    margins = {}
    for name in ("ridge", "whitened"):
        margins[name] = ((out[name]["skill"] - base["skill"])
                         if base and out[name] else None)
    out["margins"] = margins
    best_name, best_margin = max(
        ((n, m) for n, m in margins.items() if m is not None),
        key=lambda kv: kv[1], default=(None, None))
    if best_margin is not None and best_margin > 0.01:
        out["verdict"] = f"keep:{best_name}"
    else:
        out["verdict"] = "reject: no candidate clears the 0.01 bar"
    out["best"] = best_name
    return out
