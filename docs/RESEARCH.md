# Research hypotheses (H1–H5) — status
No novelty is claimed: related literature exists for every idea (order-flow imbalance — Cont et al.; Hawkes models of order flow — Bacry et al.; lead-lag/information share — Hasbrouck; VPIN — Easley et al.; meta-labeling — López de Prado). Check prior work before claiming anything.
Method: expanding-window walk-forward (embargo = one horizon of rows), baseline vs baseline+hypothesis features, block-bootstrap 95% CI of log-loss gain; verdict KEEP / REJECT / INCONCLUSIVE.
| ID | Idea | Planted-effect synthetic | Null synthetic | Real data |
|---|---|---|---|---|
| H1 | OFI vs trade-flow divergence | REJECT (no effect planted for it, as designed) | REJECT | **UNTESTED** |
| H2 | Hawkes criticality precedes fast moves | INCONCLUSIVE (effect planted; test lacked power) | INCONCLUSIVE | **UNTESTED** |
| H3 | Cross-venue lead-lag | **KEEP** (planted 5 s lag recovered) | REJECT | **UNTESTED** |
| H4 | Liquidity-vol decoupling => jumps | INCONCLUSIVE (effect planted; lacked power) | REJECT | **UNTESTED** |
| H5 | Forecast-reliability monitor | **KEEP** (planted regime sign-flip detected) | INCONCLUSIVE (no champion-era data) | **UNTESTED** |
Synthetic results validate the *measurement pipeline* (power on planted effects, no false discoveries on null). They say nothing about real markets. Reproduce: `python -m predator research --hours 4` and `--null`.
