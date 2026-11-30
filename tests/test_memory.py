import numpy as np, time
from predator.memory.store import Store, SimilarityIndex


def test_sync_store_roundtrip():
    s = Store(":memory:"); s.put("opportunities", {"ts": 1.0, "symbol": "BTCUSDT", "tier": "REJECTED", "reasons": ["spread"], "executed": 0})
    r = s.query("select * from opportunities"); assert r[0]["tier"] == "REJECTED" and "spread" in r[0]["reasons"]


def test_async_store_writes_in_background(tmp_path):
    s = Store(str(tmp_path / "t.db"), sync=False)
    for i in range(2000): s.put("system_events", {"ts": float(i), "level": "INFO", "kind": "x", "message": "m"})
    s.flush(); assert s.query("select count(*) c from system_events")[0]["c"] == 2000; s.close()


def test_similarity_index_retrieves_nearest_outcomes():
    rng = np.random.default_rng(0); ix = SimilarityIndex(4)
    for _ in range(500):
        x = rng.standard_normal(4); ix.add(x, {"y": 0 if x[0] > 0 else 1, "regime": "A"})
    r = ix.query(np.array([2.0, 0, 0, 0]), k=30); assert r["p_up"] > 0.8
    r = ix.query(np.array([-2.0, 0, 0, 0]), k=30); assert r["p_down"] > 0.8
