"""Stage 2 tests: core LPI v1 — calibration (F-04), warm-up, persistence
(F-03), ablation OOS (synthetic), live-feed bridge, per-symbol isolation.

No real network anywhere in this file. Cwd-independent (tmp_path +
Path(__file__) only) and proxy-proof (conftest sanitizer). All market
results are SYNTHETIC (deterministic generator, planted flow->price edge)
and are labeled as such — they prove the plumbing learns, nothing about
real markets.
"""
import json
import math

import pytest

from core.ablation import ablate
from core.calibration import Platt
from core.live_feed import LiveFeed
from core.lpi import LPI
from core.persistence import load_lpi, save_lpi
from core.recorded import run_recorded
from core.replay import synthetic
from core.survivor import Survivor
from core.backtest import run
from core.config import Config
from core.types import Tick
from data.replay import replay_files
from data.state_store import StateStore
from data.store import RawStore
from data.types import BookUpdate, Trade


def _ticks(seed, n, signal=0.0004):
    return list(synthetic(seed, n, signal=signal))


# --------------------------------------------------------------- calibration
def test_platt_buf_stores_raw_logit_only():
    """The calibrator buffer holds logit(RAW output) — never calibrated output."""
    cal = Platt(min_samples=10, refit_every=10)
    raws = [0.2, 0.8, 0.35, 0.65, 0.9, 0.1, 0.55, 0.45, 0.7, 0.3,
            0.6, 0.4, 0.75, 0.25, 0.85, 0.15, 0.5, 0.5, 0.62, 0.38]
    for i, p in enumerate(raws):
        cal.add_raw(p, 1.0 if i % 2 == 0 else 0.0)
    for (z, y, v), p in zip(cal.buf, raws):
        assert 1 / (1 + math.exp(-z)) == pytest.approx(p)
    assert cal.n_raw == len(raws)


def test_platt_improves_heldout_logloss_on_miscalibrated_model():
    """An overconfident raw model: Platt must improve held-out log-loss."""
    import random
    r = random.Random(7)
    # Raw model outputs 0.9/0.1 but the true rate is 0.65/0.35 (overconfident).
    train = []
    for _ in range(2000):
        y = 1.0 if r.random() < 0.65 else 0.0
        train.append((0.9 if y == 1.0 else 0.1, y))
    held = []
    for _ in range(2000):
        y = 1.0 if r.random() < 0.65 else 0.0
        held.append((0.9 if y == 1.0 else 0.1, y))

    def ll(pairs, fn):
        tot = 0.0
        for p, y in pairs:
            q = min(max(fn(p), 1e-6), 1 - 1e-6)
            tot += -(y * math.log(q) + (1 - y) * math.log(1 - q))
        return tot / len(pairs)

    cal = Platt(min_samples=300, refit_every=100)
    for p, y in train:
        cal.add_raw(p, y)
    assert cal.version >= 1  # at least one held-out-accepted refit
    assert ll(held, cal.apply) < ll(held, lambda p: p) - 0.01
    # Sane + monotone: calibrated outputs in (0, 1), ordered like the raw.
    assert 0.0 < cal.apply(0.1) < cal.apply(0.9) < 1.0


def test_platt_refit_trigger_bounded():
    """Regression: the refit trigger must use a monotonic counter, not
    len(buf) — once the capped deque is full, len(buf) % 100 == 0 stays true
    forever and refit runs on EVERY label (v1 has this latent bug too)."""
    import random
    r = random.Random(11)
    cal = Platt(min_samples=300, refit_every=100)
    for _ in range(5000):
        y = 1.0 if r.random() < 0.6 else 0.0
        cal.add_raw(0.8 if y == 1.0 else 0.2, y)
    # 5000 labels -> at most 48 refit attempts -> version stays small.
    assert cal.version <= 60


def test_lpi_pending_stores_raw_and_cal_never_feeds_back():
    """v1-bug regression: the pending queue stores the RAW output at forecast
    time, and no buffer entry added after the first accepted fit is a
    calibrated output."""
    lpi = LPI(30)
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


# ------------------------------------------------------------------ warm-up
def test_warmup_gate_blocks_trades_until_warmed():
    """No trade may open before the LPI warm-up gate opens; with the gate
    off, trades start earlier (the gate binds)."""
    ticks = _ticks(1, 3000)
    shadow = LPI(30)
    warm_ts = None
    for t in ticks:
        shadow.step(t)
        if warm_ts is None and shadow.warmed_up:
            warm_ts = t.ts
    assert warm_ts is not None
    cfg = Config()
    rep = run(ticks, cfg, LPI(30), warmup_gate=True)
    assert rep["trades"] > 0  # the gate opens and trading happens
    assert rep["first_trade_ts"] >= warm_ts  # no trade before warm-up
    rep_off = run(ticks, cfg, LPI(30), warmup_gate=False)
    assert rep_off["first_trade_ts"] < warm_ts  # without the gate it trades cold


def test_warmup_gate_is_observe_only():
    """Direct gate test: decisions are skipped while cold even when the
    Arbiter would fire — the LPI keeps learning (n_learned grows)."""
    lpi = LPI(30, warmup_labels=500)
    for t in _ticks(1, 100):
        lpi.step(t)
    assert not lpi.warmed_up and lpi.n_learned > 0
    for t in _ticks(1, 2000):
        lpi.step(t)
    assert lpi.warmed_up


def test_survivor_daily_loss_resets_next_day_drawdown_stays_latched():
    s = Survivor(Config())
    assert s.size(1000, 1000, 100, 0.1, False) > 0
    assert s.size(960, 1000, 100, 0.1, False) == 0 and s.halted
    assert s.reason == "daily loss"
    s.new_day(960)
    assert not s.halted and s.size(960, 1000, 100, 0.1, False) > 0
    s2 = Survivor(Config())
    assert s2.size(890, 1000, 100, 0.1, False) == 0 and s2.halted
    assert s2.reason == "max drawdown"
    s2.new_day(890)
    assert s2.halted  # max-drawdown latch survives the day boundary


# --------------------------------------------------------------- persistence
def test_persistence_round_trip_identical_predictions(tmp_path):
    """Train, save, fresh engine, load -> identical predictions (F-03)."""
    store = StateStore(db_path=tmp_path / "state.db")
    lpi = LPI(30)
    for t in _ticks(1, 3000):
        lpi.step(t)
    assert lpi.warmed_up
    save_lpi(store, "btc", lpi, run_id="test-run")
    assert store.load_state("core_lpi_btc") is not None
    loaded = load_lpi(store, "btc")
    assert loaded is not None
    assert loaded.warmed_up and loaded.n_learned == lpi.n_learned
    assert loaded.model.w == lpi.model.w and loaded.model.b == lpi.model.b
    # Pending is transient by design: clear both before comparing.
    lpi.pending.clear()
    loaded.pending.clear()
    cont = _ticks(2, 200)
    pa = [lpi.step(t) for t in cont]
    pb = [loaded.step(t) for t in cont]
    assert pa == pb
    assert load_lpi(store, "missing-symbol") is None


def test_backtest_periodic_save_and_reload(tmp_path):
    """backtest.run with a store saves periodically and on shutdown."""
    store = StateStore(db_path=tmp_path / "state.db")
    lpi = LPI(30)
    run(_ticks(1, 3000), Config(), lpi, store=store, run_id="bt",
        save_every_ticks=1000, save_name="btc")
    assert store.load_state("core_lpi_btc") is not None
    assert load_lpi(store, "btc").n_learned == lpi.n_learned


# ------------------------------------------------------------------- ablation
def test_ablation_oos_synthetic():
    """OOS evidence (SYNTHETIC): the base model finds the planted edge, the
    Hawkes feature beats the base out-of-sample, the frozen model finds
    none on signal=0 data, calibration does not hurt.

    n=20000 (not the 40000 of the canonical run in AUDIT.md §8.4 — same
    protocol, smaller, for suite speed): measured here base skill_cal
    +0.130, +hawkes +0.222, control -0.30..-0.39. Margins vary by test
    segment; the canonical evidence is the pre-registered n=40000 run.
    """
    rows = ablate(n=20000, train_seed=1, test_seed=2)
    assert [r["config"] for r in rows] == ["base", "+hawkes", "+cusum", "+both"]
    for r in rows:
        assert r["test"] is not None and r["test"]["n"] > 100
        assert r["control"] is not None
        assert r["control"]["skill_cal"] < 0.05  # no edge invented on noise
    base = rows[0]["test"]
    hawkes = rows[1]["test"]
    assert base["skill_cal"] > 0.05  # planted edge is learnable
    assert base["skill_cal"] >= base["skill_raw"] - 0.02  # calibration ~helps
    assert hawkes["skill_cal"] > base["skill_cal"]  # hawkes adds OOS skill


# ----------------------------------------------------------------- live feed
def _canned_events():
    """3 seconds of OKX book + trades for BTCUSDT (typed Stage 1 events)."""
    evs = []
    for s in range(3):
        evs.append(BookUpdate("okx", "BTCUSDT", float(s) + 0.1, float(s) + 0.1,
                              [(60000.0, 2.0), (59999.0, 1.0)],
                              [(60001.0, 2.0), (60002.0, 1.0)]))
        evs.append(Trade("okx", "BTCUSDT", float(s) + 0.2, float(s) + 0.2,
                         60001.0, 0.5, False))
        evs.append(Trade("okx", "BTCUSDT", float(s) + 0.8, float(s) + 0.8,
                         60000.0, 0.25, True))
    return evs


def test_live_feed_typed_events_to_ticks():
    feed = LiveFeed(["BTCUSDT"])
    out = []
    for ev in _canned_events():
        out.extend(feed.on_event(ev))
    out.extend(feed.flush(3.0))
    ticks = [t for _, t in out]
    assert len(ticks) == 3
    assert [t.ts for t in ticks] == [0, 1, 2]
    assert ticks[0].mid == pytest.approx(60000.5)
    assert ticks[0].buy_vol == pytest.approx(0.5 * 60001.0)   # USD notional
    assert ticks[0].sell_vol == pytest.approx(0.25 * 60000.0)
    stats = feed.stats()
    assert stats["ticks"] == {"BTCUSDT": 3}
    assert stats["events"] == 9


def test_live_feed_no_tick_before_book_and_future_event_causality():
    """No book -> no tick (never fabricate); an emitted tick is immutable
    even if a future-dated event arrives afterwards."""
    feed = LiveFeed(["BTCUSDT"])
    # Trades only, no book: nothing emitted.
    for ev in [Trade("okx", "BTCUSDT", 0.2, 0.2, 60001.0, 0.5, False)]:
        assert feed.on_event(ev) == []
    assert feed.flush(1.0) == []
    # Now a book + trades, then a future event: past ticks unchanged.
    feed2 = LiveFeed(["BTCUSDT"])
    first = []
    for ev in _canned_events():
        first.extend(feed2.on_event(ev))
    first.extend(feed2.flush(3.0))
    snap = [(s, t.ts, t.mid, t.buy_vol, t.sell_vol) for s, t in first]
    feed2.on_event(Trade("okx", "BTCUSDT", 60.5, 60.5, 70000.0, 5.0, False))
    assert [(s, t.ts, t.mid, t.buy_vol, t.sell_vol) for s, t in first] == snap
    # Determinism: a second feed over the same events yields identical ticks.
    feed3 = LiveFeed(["BTCUSDT"])
    second = []
    for ev in _canned_events():
        second.extend(feed3.on_event(ev))
    second.extend(feed3.flush(3.0))
    assert second == first


def test_live_feed_ignores_funding_oi_liq_but_counts_them():
    from data.types import Funding, Liquidation, OpenInterest
    feed = LiveFeed(["BTCUSDT"])
    feed.on_event(Funding("okx", "BTCUSDT", 1.0, 1.0, 0.0001))
    feed.on_event(OpenInterest("okx", "BTCUSDT", 1.0, 1.0, 12345.0))
    feed.on_event(Liquidation("okx", "BTCUSDT", 1.0, 1.0, "long", 60000.0, 1.0))
    assert feed.stats()["ignored_by_kind"] == {
        "Funding": 1, "OpenInterest": 1, "Liquidation": 1}


# ------------------------------------------------------- per-symbol behaviour
def test_per_symbol_isolation_and_scale_invariance():
    """Two LPI instances: training A never changes B, and 20x notional
    (BTC vs ETH scale) gives identical predictions (z-scores are scale-free)."""
    ticks = _ticks(5, 2500)
    scaled = [Tick(t.ts, t.bids, t.asks, t.buy_vol * 20, t.sell_vol * 20)
              for t in ticks]
    a, b = LPI(30), LPI(30)
    pa = [x for x in (a.step(t) for t in scaled) if x is not None]
    pb = [x for x in (b.step(t) for t in ticks) if x is not None]
    # Scale-free up to float rounding (EWZ accumulates 20x values): the
    # probe measured max |dp| ~6e-12, so 1e-9 has 100x margin.
    assert max(abs(x - y) for x, y in zip(pa, pb)) < 1e-9
    b2 = LPI(30)
    pb2 = [x for x in (b2.step(t) for t in ticks) if x is not None]
    assert pb2 == pb  # training A did not touch B (exact: same inputs)


# ------------------------------------------------------------------- recorded
def test_recorded_replay_runs_core(tmp_path):
    """A synthetic JSONL recording (typed events) runs through the core and
    reproduces identically on re-run (deterministic replay)."""
    raw = RawStore(root=tmp_path / "raw")
    for t in _ticks(1, 600):
        raw.write(BookUpdate("okx", "BTCUSDT", float(t.ts), float(t.ts),
                             list(t.bids), list(t.asks)))
        raw.write(Trade("okx", "BTCUSDT", float(t.ts) + 0.5, float(t.ts) + 0.5,
                        t.mid, t.buy_vol, False))
        raw.write(Trade("okx", "BTCUSDT", float(t.ts) + 0.5, float(t.ts) + 0.5,
                        t.mid, t.sell_vol, True))
    raw.close()
    files = sorted((tmp_path / "raw").glob("*.jsonl*"))
    assert files
    r1 = run_recorded([str(f) for f in files], symbols=["BTCUSDT"])
    r2 = run_recorded([str(f) for f in files], symbols=["BTCUSDT"])
    assert r1["BTCUSDT"]["trades"] == r2["BTCUSDT"]["trades"]
    assert r1["BTCUSDT"]["net_pnl"] == r2["BTCUSDT"]["net_pnl"]
    assert r1["BTCUSDT"]["n_ticks"] > 100
    assert r1["_feed"]["ticks"] == {"BTCUSDT": r1["BTCUSDT"]["n_ticks"]}
