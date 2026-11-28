"""PROJECT PREDATOR - core (PAPER only).

Integrated from the Claude delivery (incoming/stage1-claude, Stage 2 base)
and extended in Stage 2: calibration (raw-only Platt), warm-up gate +
learning-rate schedule, learned-state persistence via the Stage 1 state
store, Hawkes/CUSUM experimental features with OOS ablation, and a bridge
to the Stage 1 typed-event layer (live_feed / recorded).

Public API: Config, Tick, LPI, PaperAccount, Survivor, decide, run,
synthetic, Platt, save_lpi, load_lpi, LiveFeed, run_recorded, ablate.
"""
from .arbiter import decide
from .backtest import run
from .calibration import Platt
from .config import Config, telegram_token
from .execution import PaperAccount, walk_book
from .live_feed import LiveFeed
from .lpi import LPI
from .persistence import load_lpi, save_lpi
from .recorded import run_recorded
from .replay import synthetic
from .survivor import Survivor
from .types import Tick
from .ablation import ablate

__all__ = ["Config", "telegram_token", "Tick", "LPI", "Platt",
           "PaperAccount", "walk_book", "Survivor", "decide", "run",
           "synthetic", "save_lpi", "load_lpi", "LiveFeed", "run_recorded",
           "ablate"]
