"""Stage 3 tests: multi-horizon prediction engine (Part 7) — per-horizon
label maturity, warm-up gates, per-horizon calibration + monitoring
(demotion), multi-horizon persistence round-trip, HMM non-blocking refit +
persistence, forced-flow decision evidence, perps-feature OOS keep/reject,
prediction-object completeness.

No real network anywhere in this file. Cwd-independent (tmp_path +
Path(__file__) only) and proxy-proof (conftest sanitizer). All market
results are SYNTHETIC (deterministic generators, planted edges) and are
labeled as such — they prove the plumbing learns, nothing about real
markets.
"""
import math
import time

import pytest

from core.ablation3 import ablate_mh
from core.forced_flow import PerpsPrior, score_forced, score_prior, validate as validate_forced_flow
from core.horizons import HORIZONS, MultiHorizonLPI, tradeable
from core.lpi import EWZ, LPI
from core.monitoring import CalibrationMonitor, holm_trusted
from core.perps import PerpsFeed, PerpsState
from core.persistence import (load_multi_horizon, load_regime,
                              save_multi_horizon, save_regime)
from core.regime import RegimeEngine, VolTransitionDetector
from core.replay import synthetic, synthetic_with_perps
from core.types import Tick
from data.state_store import StateStore
from data.types import BookUpdate, Funding, Liquidation, MarkPrice, OpenInterest


def _ticks(seed, n, signal=0.0004):
    return list(synthetic(seed, n, signal=signal))


# ------------------------------------------------------- per-horizon maturity
def test_per_horizon_label_maturity_no_lookahead():
    """Each head learns only from labels matured at ITS horizon: after 100
    ticks the 30-tick head has matured labels, the 3600-tick head has none;
    the 300-tick head starts maturing only after tick 300."""
    mh = MultiHorizonLPI("BTCUSDT", warmup_labels=10 ** 9)  # warmup off the table
    for t in _ticks(1, 100):
        mh.step(t)
    assert mh.heads["very_short"].n_learned > 0
    assert mh.heads["short"].n_learned == 0
    assert mh.heads["intraday"].n_learned == 0
    assert mh.heads["multi_hour"].n_learned == 0
    for t in _ticks(1, 400)[100:]:
        mh.step(t)
    assert mh.heads["short"].n_learned > 0
    assert mh.heads["intraday"].n_learned == 0
    assert mh.heads["multi_hour"].n_learned == 0
    # Pending queues are per-horizon: the long head's queue holds ~horizon
    # entries (labels mature and leave only after 3600 ticks), the short
    # head's only ~30.
    assert len(mh.heads["multi_hour"].pending) > 300
    assert len(mh.heads["very_short"].pending) <= 40


def test_warmup_gate_per_horizon():
    """Warm-up is per horizon: the 30-tick head warms (and can go live)
    long before the 3600-tick head; an unwarmed head is observe-only and
    never tradeable, even when its raw probability is extreme."""
    mh = MultiHorizonLPI("BTCUSDT", warmup_labels=50)
    preds = {}
    for t in _ticks(1, 300):
        preds = mh.step(t)
    assert mh.heads["very_short"].warmed_up
    assert not mh.heads["multi_hour"].warmed_up
    assert preds["multi_hour"].status == "observe_only"
    assert not tradeable(preds["multi_hour"])
    # The short head warms later than very_short but earlier than intraday.
    mh2 = MultiHorizonLPI("BTCUSDT", warmup_labels=50)
    warm_at = {}
    for t in _ticks(1, 3000):
        mh2.step(t)
        for name, head in mh2.heads.items():
            if name not in warm_at and head.warmed_up:
                warm_at[name] = t.ts
    assert warm_at["very_short"] < warm_at["short"] < warm_at["intraday"]
    assert "multi_hour" not in warm_at  # needs 50 + 3600 ticks


# ------------------------------------------------------------- prediction shape
def test_prediction_object_completeness():
    """Every prediction carries all Part 7 fields, with sane values: the
    confidence interval contains p_up, probabilities are rounded (no false
    precision), the expected move has the direction's sign, evidence lists
    top features with weights, and invalidation conditions are present."""
    mh = MultiHorizonLPI("BTCUSDT", warmup_labels=50)
    last = {}
    for t in _ticks(1, 1500):
        last = mh.step(t, regime=("ACTIVE", 0.8))
    assert set(last) == set(HORIZONS)
    for name, p in last.items():
        d = p.as_dict()
        for field in ("direction", "p_up", "p_down", "confidence_interval",
                      "expected_move_bps", "typical_move_bps", "uncertainty",
                      "model_disagreement", "invalidating_conditions",
                      "supporting_evidence", "regime", "status",
                      "warmed_up", "n_learned"):
            assert field in d, f"{name} missing {field}"
        assert 0.0 < p.p_up < 1.0 and abs(p.p_up + p.p_down - 1.0) < 0.01
        lo, hi = p.confidence_interval
        assert lo <= p.p_up <= hi and 0.0 < lo < hi < 1.0
        assert p.uncertainty == pytest.approx((hi - lo) / 2, abs=0.01)
        assert p.p_up == round(p.p_up, 3)  # rounded, no false precision
        if p.direction == "UP":
            assert p.expected_move_bps >= 0
        elif p.direction == "DOWN":
            assert p.expected_move_bps <= 0
        assert p.supporting_evidence  # top features with weights
        assert all("feature" in e and "weight" in e for e in p.supporting_evidence)
        assert p.invalidating_conditions
        assert p.regime[0] == "ACTIVE"  # regime carried into the prediction
        assert 0.0 <= p.model_disagreement <= 1.0
        assert p.typical_move_bps > 0


def test_model_disagreement_spread_across_heads():
    """Disagreement is the max-min p_up spread across heads this tick (0
    when a single head speaks)."""
    mh = MultiHorizonLPI("BTCUSDT", horizons=["very_short", "short"],
                         warmup_labels=50)
    last = {}
    for t in _ticks(1, 1500):
        last = mh.step(t)
    ps = [p.p_up for p in last.values()]
    assert last["very_short"].model_disagreement == pytest.approx(max(ps) - min(ps))
    mh1 = MultiHorizonLPI("BTCUSDT", horizons=["very_short"], warmup_labels=50)
    for t in _ticks(1, 1500):
        last1 = mh1.step(t)
    assert last1["very_short"].model_disagreement == 0.0


# ------------------------------------------------------- calibration + monitor
def test_calibration_per_horizon_raw_only():
    """Each head's Platt trains only on raw outputs (same discipline as
    Stage 2): buffer entries are logit(raw_p) with version stamps, and no
    post-fit entry equals a calibrated output. Checked at the LPI level on
    the weak-signal h=300 configuration (the hardest case: slow learner,
    drifting base rate), plus a per-head version check on the full engine.
    """
    from core.lpi import LPI as _LPI
    lpi = _LPI(300, warmup_labels=100, lr=0.002, lr_warm=0.002,
               fit_intercept=False, platt_intercept=False)
    cal_outs = set()
    for t in _ticks(1, 6000):
        p = lpi.step(t)
        if p is not None:
            cal_outs.add(p)
        if lpi.pending:
            _, x, raw, _ = lpi.pending[-1]
            assert lpi.model.p(x) == raw  # stored raw == model output
    assert lpi.cal.version >= 1
    for z, y, v in lpi.cal.buf:
        if v >= 1:
            assert 1 / (1 + math.exp(-z)) not in cal_outs
    mh = MultiHorizonLPI("BTCUSDT", warmup_labels=100)
    for t in _ticks(1, 4000):
        mh.step(t)
    for name, head in mh.heads.items():
        if name == "multi_hour":
            continue  # too few matured labels in 4000 ticks for a fit
        assert head.cal.version >= 1, f"{name} calibrator never fit"


def test_monitor_demotes_on_degraded_skill_and_repromotes():
    """A head whose rolling skill degrades past the threshold is demoted to
    observe-only (and the demotion is LOGGED in events, not silent); when
    the skill recovers it is re-promoted. Hysteresis: re-promotion needs
    skill above +0.02, not just above the -0.02 demote line."""
    mon = CalibrationMonitor(30, window=1000, min_n_eff=20)
    # Degraded: confident and wrong (alternating so the window base rate
    # stays 0.5 and the skill is well-defined — an all-one-class window has
    # zero base Brier and no skill to measure).
    for i in range(700):
        mon.observe(0.9 if i % 2 == 0 else 0.1, 0.9 if i % 2 == 0 else 0.1,
                    0.0 if i % 2 == 0 else 1.0)
    assert mon.status == "observe_only"
    assert any(e["kind"] == "demoted" for e in mon.events)
    assert mon.events[0]["skill"] < -0.02
    # Recovery: confident and RIGHT — the monitor keeps scoring while
    # demoted, and the window slides to all-recovery labels.
    for i in range(1200):
        mon.observe(0.9 if i % 2 == 0 else 0.1, 0.9 if i % 2 == 0 else 0.1,
                    1.0 if i % 2 == 0 else 0.0)
    assert mon.status == "live"
    assert any(e["kind"] == "repromoted" for e in mon.events)
    # Reliability buckets: a well-calibrated head has mean_p ~= obs rate.
    buckets = mon.reliability_buckets()
    assert buckets  # populated bins only
    for lo, hi, n, mean_p, obs in buckets:
        assert 0.0 <= mean_p <= 1.0 and 0.0 <= obs <= 1.0 and n > 0


def test_monitor_needs_effective_n_before_judging():
    """Overlap-adjusted effective n: with horizon 300, 1000 resolved labels
    are only n_eff=3.3 — the monitor refuses to trust or demote until
    enough INDEPENDENT labels exist."""
    mon = CalibrationMonitor(300, window=1000, min_n_eff=20)
    for i in range(1000):
        mon.observe(0.9 if i % 2 == 0 else 0.1, 0.9 if i % 2 == 0 else 0.1,
                    0.0 if i % 2 == 0 else 1.0)
    assert mon.n_eff == pytest.approx(1000 / 300)
    assert mon.status == "live"  # cannot judge yet — not "trusted" either
    assert not mon.trusted()
    # Same degraded stream at horizon 30 (n_eff=33) DOES demote.
    mon30 = CalibrationMonitor(30, window=1000, min_n_eff=20)
    for i in range(1000):
        mon30.observe(0.9 if i % 2 == 0 else 0.1, 0.9 if i % 2 == 0 else 0.1,
                      0.0 if i % 2 == 0 else 1.0)
    assert mon30.status == "observe_only"


def test_holm_trusted_controls_family_wise_error():
    """F-10: four horizons are four chances to pass a gate. Holm across
    heads: with one strong head and three noise heads, only the strong one
    is trusted; with all noise, none is."""
    good = CalibrationMonitor(30, window=1000)
    for _ in range(800):
        good.observe(0.9, 0.9, 1.0)
        good.observe(0.1, 0.1, 0.0)
    noise = []
    for _ in range(3):
        m = CalibrationMonitor(300, window=1000)
        for i in range(800):
            m.observe(0.5, 0.5, float(i % 2))
        noise.append(m)
    out = holm_trusted([good] + noise)
    assert out == [True, False, False, False]
    # All-noise: nobody passes.
    assert holm_trusted(noise) == [False, False, False]


# --------------------------------------------------------------- persistence
def test_persistence_round_trip_multi_horizon(tmp_path):
    """Train, save, fresh engine, load -> identical predictions on the same
    continuation ticks (all heads + monitors + perps state)."""
    store = StateStore(db_path=tmp_path / "state.db")
    mh = MultiHorizonLPI("BTCUSDT", warmup_labels=100, use_perps=True)
    for t, d in list(synthetic_with_perps(1, 3000)):
        mh.step(t, perps_dict=d)
    save_multi_horizon(store, "btc", mh, run_id="test-run")
    assert store.load_state("core_mh_btc") is not None
    loaded = load_multi_horizon(store, "btc")
    assert loaded is not None
    assert loaded.heads["very_short"].n_learned == mh.heads["very_short"].n_learned
    assert loaded.perps is not None
    assert loaded.monitors["very_short"].n_total == mh.monitors["very_short"].n_total
    for head in list(mh.heads.values()) + list(loaded.heads.values()):
        head.pending.clear()
    cont = list(synthetic_with_perps(2, 200))
    pa = [mh.step(t, perps_dict=d) for t, d in cont]
    pb = [loaded.step(t, perps_dict=d) for t, d in cont]
    for a, b in zip(pa, pb):
        assert set(a) == set(b)
        for name in a:
            assert a[name].p_up == b[name].p_up
            assert a[name].status == b[name].status
    assert load_multi_horizon(store, "missing") is None


def test_regime_persistence_round_trip(tmp_path):
    """A fitted regime engine saves and reloads with identical output."""
    store = StateStore(db_path=tmp_path / "state.db")
    eng = RegimeEngine(k=3, min_samples=100, refit_every=10 ** 9)
    import random
    r = random.Random(4)
    for _ in range(300):
        eng.update([r.gauss(0, 1), abs(r.gauss(0, 1)), abs(r.gauss(0, 1))])
    eng.wait_for_fit()
    assert eng.hmm is not None
    save_regime(store, "btc", eng, run_id="test-run")
    loaded = load_regime(store, "btc")
    assert loaded is not None and loaded.hmm is not None
    assert loaded.version == eng.version
    # The filter state (alpha) is persisted: both engines step identically.
    assert loaded.update([0.1, 0.2, 0.3]) == eng.update([0.1, 0.2, 0.3])
    assert loaded.update([0.4, 0.1, 0.2]) == eng.update([0.4, 0.1, 0.2])
    eng.close()
    loaded.close()
    assert load_regime(store, "missing") is None


# ---------------------------------------------------------------------- HMM
def test_hmm_refit_never_blocks_the_loop():
    """The HMM fit runs in a background thread: while a refit is in flight,
    update() returns immediately (each call < 0.5 s even with a 2000-vector
    buffer and 40 EM iterations — the v1 fit blocked 0.83 s), and the
    fitted model eventually goes live."""
    eng = RegimeEngine(k=3, min_samples=2000, refit_every=10 ** 9, fit_iters=40)
    import random
    r = random.Random(5)
    vecs = [[r.gauss(0, 1), abs(r.gauss(0, 1)), abs(r.gauss(0, 1))]
            for _ in range(2300)]
    t0 = time.monotonic()
    for x in vecs[:2000]:
        eng.update(x)
    assert eng.refit_in_progress  # a fit was submitted at 2000 vectors
    worst = 0.0
    for x in vecs[2000:2300]:
        s = time.monotonic()
        eng.update(x)
        worst = max(worst, time.monotonic() - s)
    assert worst < 0.5, f"update blocked {worst:.2f}s during refit"
    eng.wait_for_fit(timeout=30.0)
    assert eng.hmm is not None and eng.mode == "hmm"
    assert eng.version >= 1
    assert time.monotonic() - t0 < 30.0
    name, conf = eng.update([0.1, 0.2, 0.3])
    assert name in ("QUIET", "ACTIVE", "STRESSED") and 0.0 < conf <= 1.0
    eng.close()


def test_regime_fallback_on_step_failure():
    """A malformed feature vector (wrong length) makes the HMM step raise —
    the engine falls back to the volatility-transition detector instead of
    dying, records the fallback in ``mode``, and keeps returning a regime.
    (A zero-variance stream does NOT trigger this path: the HMM fits it
    fine. The fallback is for fit/step failures, not for boring data.)"""
    import random
    r = random.Random(6)
    eng = RegimeEngine(k=3, min_samples=100, refit_every=10 ** 9)
    for _ in range(200):
        eng.update([r.gauss(0, 1), abs(r.gauss(0, 1)), abs(r.gauss(0, 1))])
    eng.wait_for_fit()
    assert eng.mode == "hmm"
    name, conf = eng.update([1.0, 2.0])  # wrong length: step raises
    assert eng.mode == "vol_fallback"
    assert name in ("QUIET", "ACTIVE", "STRESSED")
    assert 0.0 < conf <= 1.0
    eng.close()


def test_vol_transition_detector_thresholds():
    """The fallback detector: sustained low vol -> QUIET, a vol spike ->
    STRESSED, with confidence growing in |z|."""
    det = VolTransitionDetector()
    for _ in range(200):
        det.update(-7.0)  # quiet regime: EWMA settles at -7
    # A value AT the settled mean is neutral (z~0 -> ACTIVE); QUIET needs
    # log-vol BELOW its own EWMA.
    assert det.update(-7.5)[0] == "QUIET"
    name, conf = det.update(2.0)  # sudden vol spike
    assert name == "STRESSED" and conf > 0.5


# --------------------------------------------------------------- forced flow
def test_forced_flow_decision_evidence():
    """F-05, closed with numbers (SYNTHETIC): the v1 hand-set model scores
    NEGATIVE Brier skill on every scenario — including the cascade scenario
    aligned with its own priors — and its constant 0.3 confidence can never
    clear the 0.40 trade gate, so it is REJECTED as a standalone trigger.
    The learned PerpsPrior beats it on every scenario and invents nothing
    on the no-edge scenario."""
    rows = validate_forced_flow(n=8000)
    by_sc = {r["scenario"]: r for r in rows}
    for sc in ("cascade", "exhaustion", "none"):
        f = by_sc[sc]["forced"]
        assert f["skill_down"] < 0.0, f"forced {sc} should be negative"
        assert f["confidence"] == 0.3 and f["tradeable_alone"] is False
        p = by_sc[sc]["prior"]["test"]
        assert p is not None
        assert p["skill_cal"] > f["skill_down"]
    assert by_sc["cascade"]["prior"]["test"]["skill_cal"] > 0.01  # clears the bar
    assert abs(by_sc["none"]["prior"]["test"]["skill_cal"]) < 0.01  # no edge invented
    # Direct check: the prior warms up and its weights move off zero.
    from core.forced_flow import synthetic_forced_stream
    prior = PerpsPrior()
    assert not prior.warmed_up
    train = list(synthetic_forced_stream(1, 1000, "cascade"))
    labels = {i + 300: y for i, (_, y) in enumerate(train)}
    for i, (f, _) in enumerate(train):
        prior.step_with_label(f, i, labels.get(i))
    assert prior.warmed_up
    assert any(abs(w) > 1e-6 for w in prior.model.w)


# --------------------------------------------------------------------- perps
def test_perps_feed_canned_events():
    """PerpsFeed consumes canned typed OKX events (Funding/OI/Liquidation/
    MarkPrice/BookUpdate) into per-symbol state; features are finite, and
    availability counts real data (0 before any event, 4 after all kinds)."""
    feed = PerpsFeed(["BTCUSDT"])
    st = feed.state("BTCUSDT")
    assert st.n_available == 0
    assert st.features(0) == [0.0, 0.0, 0.0, 0.0]
    feed.on_event(BookUpdate("okx", "BTCUSDT", 1.0, 1.0,
                             [(60000.0, 2.0)], [(60001.0, 2.0)]))
    feed.on_event(Funding("okx", "BTCUSDT", 1.0, 1.0, 0.0001))
    feed.on_event(OpenInterest("okx", "BTCUSDT", 1.0, 1.0, 100000.0))
    feed.on_event(OpenInterest("okx", "BTCUSDT", 2.0, 2.0, 100500.0))
    feed.on_event(Liquidation("okx", "BTCUSDT", 2.0, 2.0, "long", 60000.0, 1.0))
    feed.on_event(MarkPrice("okx", "BTCUSDT", 2.0, 2.0, 60010.0, 60000.5))
    assert st.n_available == 4
    vec = st.features(2)
    assert len(vec) == 4 and all(math.isfinite(v) for v in vec)
    assert all(-5.0 <= v <= 5.0 for v in vec)  # clipped z-scores
    # Same second, same vector (cached — heads must not advance normalizers).
    assert st.features(2) == vec
    assert feed.stats()["counts"]["Funding"] == 1


def test_perps_state_persistence_round_trip():
    """PerpsState saves and reloads with identical features."""
    st = PerpsState()
    for i in range(50):
        st.update_from_dict({"funding": 0.0001 + 1e-5 * i, "oi": 100000.0 + i * 10,
                             "mark": 60000.0 + i}, ts=i, spot_mid=60000.0)
    v1 = st.features(49)
    st2 = PerpsState.from_state(st.state_dict())
    assert st2.features(49) == v1
    assert st2.n_available == st.n_available


def test_perps_feature_oos_keep_reject():
    """Perps features, OOS (SYNTHETIC, small-n suite version of the canonical
    run, short horizons only for speed): the +perps config must not destroy
    the base heads' skill, and the perps-noise control (perps_signal=0)
    must not invent skill. The keep/reject DECISION is the canonical
    n=20000 run in AUDIT.md §9 — this test proves the harness, not the
    decision."""
    horizons = ["very_short", "short"]
    rows = ablate_mh(n=4000, train_seed=1, test_seed=2, use_perps=True,
                     horizons=horizons)
    base = ablate_mh(n=4000, train_seed=1, test_seed=2, use_perps=False,
                     horizons=horizons)
    for name in horizons:
        t, b = rows["test"][name], base["test"][name]
        assert t["skill_cal"] is not None and b["skill_cal"] is not None
        assert t["skill_cal"] > b["skill_cal"] - 0.15  # no catastrophic damage
        assert rows["control"][name]["skill_cal"] < 0.05  # no edge invented
        assert base["control"][name]["skill_cal"] < 0.05


# ------------------------------------------------------- misc engine pieces
def test_ewz_prior_variance_scale():
    """EWZ with v0: a series whose variation >> level (funding rate) gets
    sane z-scores from the first observations instead of exploding."""
    z = EWZ(v0=1e-6)
    assert z.z(0.0001) == 0.0
    vals = [z.z(0.0001 + 0.001 * ((i % 5) - 2) / 2) for i in range(1, 60)]
    assert all(abs(v) < 5.0 for v in vals)
    # Scale-relative init on the same series: the first 60 values sit at
    # ~1e-4 (variance 1e-8), then a 0.0011 jump is a 10-sigma event.
    z2 = EWZ()
    for _ in range(60):
        z2.z(0.0001)
    assert abs(z2.z(0.0011)) > 5.0


def test_lpi_perps_features_change_predictions():
    """A head with use_perps=True consumes the perps vector (feature count
    grows by 4) and its predictions move when the perps vector moves."""
    ticks = _ticks(1, 1200)
    a = LPI(30, use_perps=True)
    b = LPI(30, use_perps=False)
    assert a.n_features == b.n_features + 4
    assert a.feature_names[-4:] == ["funding_z", "oi_chg", "liq_flow", "divergence"]
    pa = [a.step(t, [1.0, 1.0, 1.0, 1.0]) for t in ticks]
    pb = [b.step(t) for t in ticks]
    pa = [x for x in pa if x is not None]
    pb = [x for x in pb if x is not None]
    assert pa != pb
