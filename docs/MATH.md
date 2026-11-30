# Mathematical models (what is implemented)
* **OFI** (Cont–Kukanov–Stoikov event form), queue imbalance, depth imbalance (flat and 1/(1+level) weighted), microprice displacement.
* **VPIN-lite**: volume-bucket |buy−sell|/V (adaptive bucket = 1/50 of recent 300 s volume). A proxy, not the full VPIN.
* **Kyle lambda**: OLS slope of 1 s mid change (bps) on net signed notional ($1000), 60 s window; up/down asymmetry.
* **Hawkes**: univariate exponential kernel per aggressor side; EM with fixed beta (grid), branching ratio n=alpha/beta, load=λ(t)/μ. Not a full cross-excitation multivariate model. Parameter recovery tested on simulated Hawkes data.
* **HMM**: diagonal Gaussian, scaled Baum–Welch + online forward filter on (log σ, |flow|, Hawkes load); recovery tested.
* **Change-point**: standardized two-sided CUSUM; Page–Hinkley on model loss for drift.
* **Entropy**: normalized histogram entropy of 1 s returns. **Absorption / liquidity-volatility decoupling**: documented proxies.
* **Forecast**: triple-barrier labels (barrier = max(k·σ_h, min bps); classes UP/DOWN/TIMEOUT); online softmax (Adam, decaying step) members `full`, `micro`, adaptive `prior`; loss-weighted ensemble; temperature calibration; champion/challenger promotion by paired prequential log-loss comparison on stride-thinned labels (variance inflated ×√2), margin 0.002 nat and t>2 (first champion) / >2.5 (replacement); rollback if champion is significantly worse than the prior.
* **EV**: EV = P_t(w−2f_m) + P_s(−w−f_m−f_t−slip) + P_o(−(f_m+f_t)−s/2) − adverse-selection haircut; lower bound EV − 1·SE. Required: LCB ≥ `MIN_EV_BPS`.
* **Not implemented**: DeepLOB/TCN/Transformers, optimal transport, game theory, EVT, cointegration/stat-arb (listed as UNAVAILABLE).
