from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

def _float(name, default):
    return float(os.getenv(name, default))

def _int(name, default):
    return int(os.getenv(name, default))

@dataclass(frozen=True)
class Config:
    trading_mode: str = os.getenv("TRADING_MODE", "PAPER").upper()
    live_enabled: bool = os.getenv("LIVE_TRADING_ENABLED", "False").lower() in ("1", "true", "yes")
    initial_capital: float = _float("INITIAL_CAPITAL", 1000)
    symbols: tuple = tuple(s.strip().upper() for s in os.getenv("SYMBOLS", "BTCUSDT,ETHUSDT,SOLUSDT").split(",") if s.strip())
    ws_url: str = os.getenv("BINANCE_WS_URL", "wss://fstream.binance.com/stream")
    rest_url: str = os.getenv("BINANCE_REST_URL", "https://fapi.binance.com")
    # Depth-snapshot path on rest_url. Futures default (/fapi/v1/depth).
    # Spot via Binance Vision (public, no geo-block) uses /api/v3/depth.
    depth_path: str = os.getenv("BINANCE_DEPTH_PATH", "/fapi/v1/depth")
    db_path: str = os.getenv("DB_PATH", "data/predator.db")
    fee_rate: float = _float("FEE_RATE", .0004)
    slippage_bps: float = _float("SLIPPAGE_BPS", 2)
    risk_per_trade: float = _float("RISK_PER_TRADE", .005)
    max_daily_loss: float = _float("MAX_DAILY_LOSS", .03)
    max_drawdown: float = _float("MAX_DRAWDOWN", .10)
    max_open_positions: int = _int("MAX_OPEN_POSITIONS", 3)
    max_gross_exposure: float = _float("MAX_GROSS_EXPOSURE", 1.0)
    stop_atr_mult: float = _float("STOP_ATR_MULT", 1.8)
    target_r_mult: float = _float("TARGET_R_MULT", 2.0)
    cooldown_seconds: int = _int("COOLDOWN_SECONDS", 60)
    min_score: float = _float("MIN_SCORE", .62)
    stale_seconds: int = _int("STALE_SECONDS", 8)
    book_levels: int = _int("BOOK_LEVELS", 20)
    telegram_token: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
    telegram_users: tuple = tuple(x.strip() for x in os.getenv("TELEGRAM_ALLOWED_USER_IDS", "").split(",") if x.strip())

    def validate(self):
        if self.trading_mode != "PAPER" or self.live_enabled:
            raise ValueError("Safety lock: PROJECT PREDATOR only supports PAPER mode; live trading is disabled.")
        if self.initial_capital <= 0: raise ValueError("INITIAL_CAPITAL must be positive")
        if not self.symbols: raise ValueError("At least one symbol is required")
        if len(set(self.symbols)) != len(self.symbols): raise ValueError("Duplicate symbols configured")
        if not 0 <= self.fee_rate < .02: raise ValueError("FEE_RATE out of range")
        if not 0 <= self.slippage_bps < 500: raise ValueError("SLIPPAGE_BPS out of range")
        if not 0 < self.risk_per_trade <= .02: raise ValueError("RISK_PER_TRADE must be in (0, 0.02]")
        if not 0 < self.max_daily_loss <= .2 or not 0 < self.max_drawdown <= .5: raise ValueError("Risk limits out of range")
        if self.max_open_positions < 1 or self.book_levels < 5: raise ValueError("Invalid position/depth setting")
        return self

CONFIG = Config().validate()
