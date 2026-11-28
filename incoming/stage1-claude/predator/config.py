from dataclasses import dataclass
import os

@dataclass(frozen=True)
class Config:
    trading_mode: str = "PAPER"
    live_trading_enabled: bool = False
    initial_capital: float = 1000.0
    taker_fee: float = 0.0004
    latency_ticks: int = 1
    horizon: int = 30          # ticks
    max_risk_per_trade: float = 0.005
    max_leverage: float = 3.0
    daily_loss_limit: float = 0.03
    max_drawdown: float = 0.10
    min_edge_bps: float = 1.0

    def __post_init__(self):
        if self.trading_mode != "PAPER" or self.live_trading_enabled:
            raise RuntimeError("Live trading is not implemented. PAPER only.")

def telegram_token():
    return os.environ.get("TELEGRAM_BOT_TOKEN")  # never hardcoded
