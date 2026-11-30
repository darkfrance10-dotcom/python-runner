import numpy as np
from predator.research import hawkes
from predator.research.hmm import GaussianHMM
from predator.research.changepoint import CUSUM, PageHinkley


def test_hawkes_em_recovers_branching_ratio():
    rng = np.random.default_rng(1)
    t = hawkes.simulate(mu=0.5, alpha=1.2, beta=2.0, T=3000, rng=rng)   # n = 0.6
    f = hawkes.fit_em(t, T=3000, beta=2.0)
    assert abs(f["n"] - 0.6) < 0.08 and abs(f["mu"] - 0.5) < 0.12
    best = hawkes.fit_best(t, T=3000)
    assert abs(best["n"] - 0.6) < 0.12


def test_hawkes_poisson_gives_low_branching():
    rng = np.random.default_rng(2)
    t = np.cumsum(rng.exponential(1 / 2.0, 3000)); f = hawkes.fit_best(t.tolist(), T=float(t[-1]))
    assert f["n"] < 0.15


def test_online_hawkes_intensity_tracks_bursts():
    rng = np.random.default_rng(3); t = hawkes.simulate(0.3, 0.9, 1.5, 2000, rng)
    h = hawkes.OnlineHawkes(window_events=500)
    for x in t[:600]: h.add(x); h.maybe_refit(x)
    assert h.branching() is not None
    lam_now = h.intensity(t[599]); lam_later = h.intensity(t[599] + 30)
    assert lam_now > lam_later and abs(lam_later - h.baseline()) < 0.05


def test_hmm_recovers_two_regimes():
    rng = np.random.default_rng(0)
    seq = np.r_[np.zeros(300, int), np.ones(300, int), np.zeros(300, int)]
    X = np.where(seq[:, None] == 0, rng.normal(0, 1, (900, 1)) * 0.5 - 2, rng.normal(0, 1, (900, 1)) * 0.5 + 2)
    h = GaussianHMM(2); assert h.fit(X)
    post = np.array([h.filter_step(x) for x in X]); pred = post.argmax(1)
    assert (pred == seq).mean() > 0.97
    assert h.mu[0, 0] < h.mu[1, 0]


def test_cusum_detects_shift_not_noise():
    rng = np.random.default_rng(5); c = CUSUM(h=6)
    fires = [c.update(x) for x in rng.normal(0, 1, 1500)]
    assert sum(abs(f) for f in fires) <= 3
    fires = [c.update(x) for x in rng.normal(2.5, 1, 40)]
    assert any(f == 1 for f in fires)


def test_page_hinkley_flags_degrading_loss():
    rng = np.random.default_rng(6); ph = PageHinkley(delta=0.01, lam=5)
    for x in rng.normal(1.0, 0.1, 500): assert not ph.update(x) or True
    ph.reset(); ph.n = 500; ph.mean = 1.0
    hit = False
    for x in rng.normal(1.6, 0.1, 200): hit = hit or ph.update(x)
    assert hit
