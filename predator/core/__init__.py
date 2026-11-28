"""PROJECT PREDATOR - core (PAPER only).

Integrated from the Claude delivery (incoming/stage1-claude, Stage 2 base)
and extended in Stage 2: calibration (raw-only Platt), warm-up gate +
learning-rate schedule, learned-state persistence via the Stage 1 state
store, Hawkes/CUSUM experimental features with OOS ablation, and a bridge
to the Stage 1 typed-event layer (live_feed / recorded).

Public API: Config, Tick, LPI, PaperAccount, Survivor, decide, run,
synthetic, Platt, save_lpi, load_lpi, LiveFeed, run_recorded, ablate,
MultiHorizonLPI, Prediction, HORIZONS, CalibrationMonitor, PerpsState,
PerpsFeed, RegimeEngine, PerpsPrior, save/load_multi_horizon, save/load_regime.
"""
from .arbiter import decide
from .backtest import run
from .calibration import Platt
from .config import Config, telegram_token
from .correlation import (DEFAULT_CORRELATIONS, CorrelationMatrix,
                          correlated_exposure)
from .execution import PaperAccount, walk_book
from .forced_flow import PerpsPrior, score_forced, score_prior, validate as validate_forced_flow
from .horizons import HORIZONS, MultiHorizonLPI, Prediction, tradeable
from .live_feed import LiveFeed
from .lpi import LPI
from .monitoring import CalibrationMonitor, holm_trusted
from .perps import PerpsFeed, PerpsState
from .persistence import (load_lpi, load_multi_horizon, load_regime, save_lpi,
                          save_multi_horizon, save_regime)
from .recorded import run_recorded
from .regime import RegimeEngine, VolTransitionDetector
from .replay import synthetic, synthetic_with_perps
from .sizing import size_position, stop_distance
from .survivor import Survivor
from .types import Tick
from .ablation import ablate

__all__ = ["Config", "telegram_token", "Tick", "LPI", "Platt",
           "PaperAccount", "walk_book", "Survivor", "decide", "run",
           "synthetic", "synthetic_with_perps", "save_lpi", "load_lpi",
           "LiveFeed", "run_recorded", "ablate",
           "HORIZONS", "MultiHorizonLPI", "Prediction", "tradeable",
           "CalibrationMonitor", "holm_trusted",
           "PerpsState", "PerpsFeed", "RegimeEngine", "VolTransitionDetector",
           "PerpsPrior", "score_forced", "score_prior", "validate_forced_flow",
           "CorrelationMatrix", "correlated_exposure", "DEFAULT_CORRELATIONS",
           "size_position", "stop_distance",
           "save_multi_horizon", "load_multi_horizon",
           "save_regime", "load_regime"]
