import numpy as np, math
from predator.config import Config
from predator.models.forecast import ForecastEngine, OnlineSoftmax, TemperatureCalibrator, ModelRegistry, ece
from predator.research.features import FEATURE_NAMES

D = len(FEATURE_NAMES)


def test_online_softmax_learns_a_planted_signal_and_null_does_not_beat_prior():
    rng = np.random.default_rng(0); m = OnlineSoftmax(D)
    losses = []
    for _ in range(4000):
        x = rng.standard_normal(D); s = x[3]; p = np.array([1 / (1 + math.exp(-2 * s)) * 0.8, (1 - 1 / (1 + math.exp(-2 * s))) * 0.8, 0.2])
        y = int(rng.choice(3, p=p / p.sum())); losses.append(-math.log(m.proba(x)[y])); m.update(x, y)
    assert np.mean(losses[-500:]) < np.mean(losses[:200]) - 0.05
    m2 = OnlineSoftmax(D); l2 = []
    for _ in range(4000):
        x = rng.standard_normal(D); y = int(rng.choice(3, p=[0.3, 0.3, 0.4])); l2.append(-math.log(m2.proba(x)[y])); m2.update(x, y)
    prior = -sum(p * math.log(p) for p in [0.3, 0.3, 0.4])
    assert np.mean(l2[-1000:]) > prior - 0.005      # no free lunch on noise


def test_calibrator_fixes_overconfidence():
    rng = np.random.default_rng(1); cal = TemperatureCalibrator(min_n=100, refit_every=50)
    for _ in range(1500):
        true = np.array([0.4, 0.3, 0.3]); y = int(rng.choice(3, p=true)); over = np.array([0.9, 0.05, 0.05]); cal.observe(over, y)
    assert cal.T > 2.0


def test_registry_promote_rollback():
    r = ModelRegistry(None); assert r.champion() is None
    r.promote({"full": 1}, {"x": 1}, 0.0, "a"); r.promote({"full": 2}, {"x": 2}, 1.0, "b")
    assert r.champion()["version"] == 2 and r.rollback(2.0, "bad") == 1 and r.champion()["version"] == 1
    assert r.rollback(3.0, "bad2") is None and r.champion() is None


def _feed(fe, rng, n, signal=True, w=0.0006):
    cfg = fe.cfg; mid = 100.0; t = 0.0
    for i in range(n):
        x = rng.standard_normal(D); x[5] = rng.standard_normal()
        meta = {"sigma_h_bps": 6.0, "mid": mid}
        pred = fe.predict(x, meta, t); live = fe.live_predict(x)
        fe.register(t, x, mid, max(6.0, 6.0), pred, live)
        # outcome: planted dependence on x[5] (or none)
        s = x[5] if signal else 0.0; pu = 0.5 / (1 + math.exp(-1.5 * s)) * 1.6; pu = min(pu, 0.8)
        y = int(rng.choice(3, p=[pu, max(0.0, 0.8 - pu), 0.2]))
        fe.resolve_direct = None
        for pd in list(fe.pending):
            fe.pending.remove(pd); fe._learn(pd, y, 10.0, t)
        t += 1.0


def test_champion_only_promoted_with_signal_and_not_on_noise():
    cfg = Config(warmup_labels=300)
    fe = ForecastEngine(cfg); _feed(fe, np.random.default_rng(2), 9000, signal=True)
    assert fe.registry.champion() is not None and fe.registry.champion()["metrics"]["t"] > 2
    fn = ForecastEngine(cfg); _feed(fn, np.random.default_rng(3), 9000, signal=False)
    assert fn.registry.champion() is None      # unvalidated model never becomes champion on pure noise
