"""python run_paper.py  -> SYNTHETIC out-of-sample demo (train on seed 1, freeze, test on seed 2)."""
from predator.config import Config
from predator.lpi import LPI
from predator.replay import synthetic
from predator.backtest import run
cfg = Config()
lpi = LPI(cfg.horizon)
print("train:", run(synthetic(1, 40000), cfg, lpi))
lpi.learn = False; lpi.pending.clear()
print("test (frozen, unseen seed):", run(synthetic(2, 40000), cfg, lpi))
print("control (no signal in data):", run(synthetic(3, 40000, signal=0.0), cfg, LPI(cfg.horizon)))
