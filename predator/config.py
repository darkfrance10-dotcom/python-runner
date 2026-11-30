"""Configuration. Loaded lazily from the environment; PAPER mode is a hard safety lock."""
from __future__ import annotations
import os
from dataclasses import dataclass, field, replace

try:  # optional
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    load_dotenv = None


def _f(env, k, d): return float(env.get(k, d))
def _i(env, k, d): return int(env.get(k, d))
def _b(env, k, d): return str(env.get(k, d)).strip().lower() in ("1", "true", "yes", "on")
def _t(env, k, d): return tuple(x.strip() for x in str(env.get(k, d)).split(",") if x.strip())


@dataclass(frozen=True)
class Config:
    # --- safety lock ---
    trading_mode: str = "PAPER"
    live_trading_enabled: bool = False
    # --- universe ---
    symbols: tuple = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    venues: tuple = ("binance", "bybit", "okx")
    primary_venue: str = "binance"
    # --- capital / costs (Binance USD-M VIP0 defaults; verify against your account) ---
    initial_capital: float = 1000.0
    maker_fee: float = 0.0002
    taker_fee: float = 0.0005
    latency_ms: float = 150.0
    max_leverage: float = 5.0
    # --- decision / prediction ---
    decision_interval_s: float = 1.0
    horizon_s: float = 60.0
    barrier_k: float = 1.0            # barrier = max(k * sigma_horizon, min_barrier_bps)
    min_barrier_bps: float = 6.0
    min_ev_bps: float = 1.0           # required lower-confidence-bound EV after costs
    min_prob_edge: float = 0.05       # P(target)-P(stop) minimum
    max_uncertainty: float = 0.75
    warmup_labels: int = 300          # labels before the predictor may trade
    entry_timeout_s: float = 8.0
    max_hold_s: float = 90.0
    cooldown_s: float = 30.0
    # --- risk (SURVIVOR) ---
    risk_per_trade: float = 0.005
    max_daily_loss: float = 0.03
    max_drawdown: float = 0.10
    max_open_positions: int = 2
    max_gross_exposure: float = 2.0   # x equity (notional)
    max_corr_group_exposure: float = 1.2
    max_symbol_concentration: float = 0.7
    stale_seconds: float = 5.0
    min_data_quality: float = 0.7
    # --- storage / io ---
    db_path: str = "data/predator.db"
    data_dir: str = "data"
    model_dir: str = "data/models"
    state_path: str = "data/state.json"
    audit_path: str = "data/survivor_audit.jsonl"
    telegram_audit_path: str = "data/telegram_audit.jsonl"
    event_calendar_path: str = "config/events.csv"
    book_levels: int = 20
    # --- telegram (token only from env; never log) ---
    telegram_token: str = field(default="", repr=False)
    telegram_users: tuple = ()
    telegram_rate_per_10s: int = 6

    def validate(self) -> "Config":
        if self.trading_mode.upper() != "PAPER" or self.live_trading_enabled:
            raise ValueError("SAFETY LOCK: PROJECT PREDATOR supports TRADING_MODE=PAPER and LIVE_TRADING_ENABLED=False only.")
        if self.initial_capital <= 0: raise ValueError("INITIAL_CAPITAL must be > 0")
        if not self.symbols: raise ValueError("SYMBOLS empty")
        if self.primary_venue not in self.venues: raise ValueError("PRIMARY_VENUE must be in VENUES")
        if not 0 <= self.maker_fee < .01 or not 0 <= self.taker_fee < .01: raise ValueError("fee out of range")
        if not 0 < self.risk_per_trade <= .02: raise ValueError("RISK_PER_TRADE must be in (0, 0.02]")
        if not 0 < self.max_daily_loss <= .2 or not 0 < self.max_drawdown <= .5: raise ValueError("loss limits out of range")
        if self.max_leverage <= 0 or self.max_leverage > 20: raise ValueError("MAX_LEVERAGE out of range")
        if self.horizon_s < 5 or self.decision_interval_s <= 0: raise ValueError("invalid horizon / interval")
        return self

    def with_(self, **kw) -> "Config":
        return replace(self, **kw).validate()

    @classmethod
    def from_env(cls, env=None, load_dotenv_file=True) -> "Config":
        if env is None:
            if load_dotenv_file and load_dotenv: load_dotenv()
            env = os.environ
        d = cls()
        kw = dict(
            trading_mode=env.get("TRADING_MODE", d.trading_mode).upper(),
            live_trading_enabled=_b(env, "LIVE_TRADING_ENABLED", "False"),
            symbols=tuple(s.upper() for s in _t(env, "SYMBOLS", ",".join(d.symbols))),
            venues=tuple(s.lower() for s in _t(env, "VENUES", ",".join(d.venues))),
            primary_venue=env.get("PRIMARY_VENUE", d.primary_venue).lower(),
            initial_capital=_f(env, "INITIAL_CAPITAL", d.initial_capital),
            maker_fee=_f(env, "MAKER_FEE", d.maker_fee), taker_fee=_f(env, "TAKER_FEE", d.taker_fee),
            latency_ms=_f(env, "LATENCY_MS", d.latency_ms), max_leverage=_f(env, "MAX_LEVERAGE", d.max_leverage),
            horizon_s=_f(env, "HORIZON_S", d.horizon_s), min_ev_bps=_f(env, "MIN_EV_BPS", d.min_ev_bps),
            risk_per_trade=_f(env, "RISK_PER_TRADE", d.risk_per_trade), max_daily_loss=_f(env, "MAX_DAILY_LOSS", d.max_daily_loss),
            max_drawdown=_f(env, "MAX_DRAWDOWN", d.max_drawdown), max_open_positions=_i(env, "MAX_OPEN_POSITIONS", d.max_open_positions),
            max_gross_exposure=_f(env, "MAX_GROSS_EXPOSURE", d.max_gross_exposure),
            stale_seconds=_f(env, "STALE_SECONDS", d.stale_seconds),
            db_path=env.get("DB_PATH", d.db_path), data_dir=env.get("DATA_DIR", d.data_dir),
            model_dir=env.get("MODEL_DIR", d.model_dir), state_path=env.get("STATE_PATH", d.state_path),
            telegram_token=env.get("TELEGRAM_BOT_TOKEN", ""), telegram_users=_t(env, "TELEGRAM_ALLOWED_USER_IDS", ""),
        )
        return cls(**kw).validate()


def load_config() -> Config:
    return Config.from_env()
