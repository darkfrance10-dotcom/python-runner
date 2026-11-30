import numpy as np
from predator.research import hypotheses as H


def synth(n=6000, signal=True, seed=0):
    rng = np.random.default_rng(seed); X = rng.standard_normal((n, len(H.FEATURE_NAMES))); h = rng.standard_normal(n)
    X[:, H.IDX["depth_imb5"]] = h + 0.3 * rng.standard_normal(n); X[:, H.IDX["tf_imb_10"]] = 0.5 * h + rng.standard_normal(n)
    extra = rng.standard_normal(n); X[:, H.IDX["ofi_z10"]] = extra
    p = 1 / (1 + np.exp(-(1.2 * h + (1.0 * extra if signal else 0.0)))); y = np.where(rng.random(n) < p, 0, 1)
    return {"X": X, "y": y, "age": np.full(n, 20.0), "H": 60.0, "ts": np.arange(n), "pred_probs": np.full((n, 3), np.nan), "rolling_skill": np.zeros(n)}


def test_framework_detects_planted_incremental_feature_and_rejects_null():
    spec = H.HYPOTHESES["H1_ofi_flow_divergence"]
    assert H.evaluate(synth(signal=True), "H1", spec)["verdict"] == "KEEP"
    assert H.evaluate(synth(signal=False, seed=1), "H1", spec)["verdict"] in ("REJECT", "INCONCLUSIVE")   # never KEEP on noise
