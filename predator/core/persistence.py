"""Learned-state persistence for the core LPI (Stage 2, audit F-03).

All learned state of one LPI instance is saved through the Stage 1
versioned state store (``data.state_store.StateStore``) under one name,
``core_lpi_<name>`` (default name "default"), version 1, as JSON:

- online-logit weights / bias / lr schedule / n_updates
- both EWZ normalizers (mean / var / n)
- Platt calibrator (a, b, version, raw-only buffer, n_raw)
- Hawkes / CUSUM state when those features are enabled
- n_learned (the warm-up clock)

Save points: periodically during a run (``backtest.run`` ``save_every_ticks``)
and once at the end (shutdown save). Load at startup: a fresh LPI built from
the saved state produces IDENTICAL predictions to the saved one (tested —
the round-trip test steps both on the same ticks and compares exactly).

NOT saved, by design: the pending queue (labels in flight at shutdown are
lost, bounded by ``horizon`` ticks) and the ``resolved`` evaluation deque
(diagnostics only; it rebuilds as new labels mature).
"""
import json
import logging

from .horizons import MultiHorizonLPI
from .lpi import LPI
from .regime import RegimeEngine

log = logging.getLogger("predator.core.persistence")

STATE_VERSION = 1


def state_name(name):
    return f"core_lpi_{name}"


def mh_state_name(name):
    return f"core_mh_{name}"


def regime_state_name(name):
    return f"core_regime_{name}"


def save_lpi(store, name, lpi, run_id=""):
    """Save one LPI instance to the state store (atomic upsert)."""
    store.save_state(state_name(name), STATE_VERSION,
                     json.dumps(lpi.state_dict()), run_id)


def load_lpi(store, name, **overrides):
    """Load one LPI instance from the state store.

    Returns a fresh LPI (``LPI.from_state``) or None when nothing usable is
    stored (missing state, corrupt payload, or version mismatch the caller
    cannot handle — the store already warns in those cases). Never raises
    for a bad stored row: the caller falls back to a fresh LPI.
    """
    rec = store.load_state(state_name(name), expected_version=STATE_VERSION)
    if rec is None:
        return None
    try:
        d = rec.payload_json()
        if d.get("version") != STATE_VERSION:
            log.warning("core_lpi %r: stored version %s, expected %s; ignoring",
                        name, d.get("version"), STATE_VERSION)
            return None
        lpi = LPI.from_state(d)
    except (ValueError, TypeError, KeyError, AttributeError) as e:
        log.warning("core_lpi %r: stored payload unusable (%s); starting fresh",
                    name, e)
        return None
    for k, v in overrides.items():
        setattr(lpi, k, v)
    return lpi


def save_multi_horizon(store, name, mh, run_id=""):
    """Save a MultiHorizonLPI (all heads + monitors + perps state)."""
    store.save_state(mh_state_name(name), STATE_VERSION,
                     json.dumps(mh.state_dict()), run_id)


def load_multi_horizon(store, name):
    """Load a MultiHorizonLPI or None (missing/corrupt/version mismatch)."""
    rec = store.load_state(mh_state_name(name), expected_version=STATE_VERSION)
    if rec is None:
        return None
    try:
        d = rec.payload_json()
        if d.get("version") != STATE_VERSION:
            log.warning("core_mh %r: stored version %s, expected %s; ignoring",
                        name, d.get("version"), STATE_VERSION)
            return None
        return MultiHorizonLPI.from_state(d)
    except (ValueError, TypeError, KeyError, AttributeError) as e:
        log.warning("core_mh %r: stored payload unusable (%s); starting fresh",
                    name, e)
        return None


def save_regime(store, name, engine, run_id=""):
    """Save a RegimeEngine (HMM params + normalizer + vol fallback state)."""
    store.save_state(regime_state_name(name), STATE_VERSION,
                     json.dumps(engine.state_dict()), run_id)


def load_regime(store, name):
    """Load a RegimeEngine or None (missing/corrupt/version mismatch)."""
    rec = store.load_state(regime_state_name(name), expected_version=STATE_VERSION)
    if rec is None:
        return None
    try:
        d = rec.payload_json()
        if d.get("version") != STATE_VERSION:
            log.warning("core_regime %r: stored version %s, expected %s; ignoring",
                        name, d.get("version"), STATE_VERSION)
            return None
        return RegimeEngine.from_state(d)
    except (ValueError, TypeError, KeyError, AttributeError) as e:
        log.warning("core_regime %r: stored payload unusable (%s); starting fresh",
                    name, e)
        return None
