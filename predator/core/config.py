from dataclasses import dataclass
import os

@dataclass(frozen=True)
class Config:
    trading_mode: str = "PAPER"
    live_trading_enabled: bool = False
    initial_capital: float = 1000.0
    taker_fee: float = 0.0004
    maker_fee: float = 0.0002    # Stage 7 (Part 9) — resting-limit (maker)
    # fee; a parameter, not a measured exchange fee schedule. OKX-style
    # maker < taker; both are configurable per deployment.
    impact_kappa_bps: float = 10.0  # Stage 7 — linear temporary impact:
    # impact_bps = kappa * participation (taking 100% of the side's
    # offered depth moves the price 10 bps against you). A modelling
    # choice, not a measured market constant (AUDIT.md §13).
    twap_participation: float = 0.10  # Stage 7 — max fraction of the
    # side's offered depth one TWAP child may take.
    funding_interval_s: float = 28800.0  # Stage 7 — OKX perps funding
    # interval (8 h). The rate itself is never assumed: it must arrive
    # from the OKX funding feed; a missing rate is recorded, not invented.
    latency_ticks: int = 1
    horizon: int = 30          # ticks
    max_risk_per_trade: float = 0.005
    max_leverage: float = 3.0
    daily_loss_limit: float = 0.03
    max_drawdown: float = 0.10
    min_edge_bps: float = 1.0
    # Stage 6 (Part 8) — SURVIVOR exposure / emergency limits. All are
    # fractions of equity unless stated; defaults are conservative and
    # documented in AUDIT.md §12. A single symbol may hold at most 60%
    # of equity in notional; total notional at most 150% (leverage cap
    # 3x still binds per trade); correlation-adjusted notional at most
    # 100% (a BTC+ETH book must not behave like 2x BTC).
    max_symbol_exposure: float = 0.60
    max_total_exposure: float = 1.50
    max_correlated_exposure: float = 1.00
    max_slippage_bps: float = 15.0   # ARBITER feasibility: max one-way
    # walk-the-book slippage for the intended size.
    min_fill_fraction: float = 0.5    # ARBITER feasibility: the book must
    # absorb at least this fraction of the intended size (a partial fill
    # of the rest is a modeled execution outcome, Stage 7); below it the
    # size is unfillable and the decision is REJECT.
    max_disagreement: float = 0.35   # ARBITER: max p_up spread across
    # horizons before the decision waits (models disagree too much).
    error_halt_threshold: int = 5    # consecutive errors -> emergency halt
    feed_stale_halt_s: float = 60.0  # feed staleness beyond this -> halt
    gtc_ttl_s: float = 30.0  # Stage 8 — GTC working-order time to live,
    # seconds of EVENT time from the decision tick (v1 had the same 30 s
    # TTL). A resting GTC limit older than this is cancelled by the
    # runtime and can never fill after expiry.

    def __post_init__(self):
        if self.trading_mode != "PAPER" or self.live_trading_enabled:
            raise RuntimeError("Live trading is not implemented. PAPER only.")
        for name in ("max_symbol_exposure", "max_total_exposure",
                     "max_correlated_exposure"):
            if getattr(self, name) <= 0:
                raise ValueError(f"Config.{name} must be > 0")
        if self.max_slippage_bps <= 0 or self.max_disagreement <= 0:
            raise ValueError("Config.max_slippage_bps / max_disagreement must be > 0")
        if not 0.0 < self.min_fill_fraction <= 1.0:
            raise ValueError("Config.min_fill_fraction must be in (0, 1]")
        if self.error_halt_threshold < 1 or self.feed_stale_halt_s <= 0:
            raise ValueError("Config.error_halt_threshold / feed_stale_halt_s invalid")
        if self.gtc_ttl_s <= 0:
            raise ValueError("Config.gtc_ttl_s must be > 0")
        if self.maker_fee < 0 or self.taker_fee < 0 or self.impact_kappa_bps < 0:
            raise ValueError("Config.maker_fee / taker_fee / impact_kappa_bps must be >= 0")
        if not 0.0 < self.twap_participation <= 1.0:
            raise ValueError("Config.twap_participation must be in (0, 1]")
        if self.funding_interval_s <= 0:
            raise ValueError("Config.funding_interval_s must be > 0")

def telegram_token():
    return os.environ.get("TELEGRAM_BOT_TOKEN")  # never hardcoded
