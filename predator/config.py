"""Configuration. Fails closed: anything other than explicit PAPER mode aborts startup."""
import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # dotenv optional
    pass


class LiveTradingForbidden(RuntimeError):
    pass


@dataclass(frozen=True)
class Config:
    trading_mode: str
    live_trading_enabled: bool
    initial_capital: float
    telegram_token: str
    authorized_user_id: int

    def __repr__(self):  # never leak the token
        return (f"Config(mode={self.trading_mode}, live={self.live_trading_enabled}, "
                f"capital={self.initial_capital}, token=***, user={self.authorized_user_id})")


def load_config(env=None) -> Config:
    e = os.environ if env is None else env
    mode = e.get("TRADING_MODE", "PAPER").strip().upper()
    live = e.get("LIVE_TRADING_ENABLED", "False").strip().lower() in ("1", "true", "yes")
    if mode != "PAPER" or live:
        raise LiveTradingForbidden("Only TRADING_MODE=PAPER with LIVE_TRADING_ENABLED=False is allowed at this stage.")
    return Config(
        trading_mode=mode,
        live_trading_enabled=False,
        initial_capital=float(e.get("INITIAL_CAPITAL", "1000")),
        telegram_token=e.get("TELEGRAM_BOT_TOKEN", ""),
        authorized_user_id=int(e.get("TELEGRAM_AUTHORIZED_USER_ID", "0") or 0),
    )
