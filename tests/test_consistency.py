"""Offline SQL features must match streaming features (train/serve skew)."""
import numpy as np
from fraud.data_gen import generate_transactions
from fraud.features import FEATURES, offline_features_duckdb, streaming_features

def test_offline_online_consistency():
    df = generate_transactions(n=5000, seed=3)
    online = streaming_features(df).sort_values("transaction_id").reset_index(drop=True)
    offline = offline_features_duckdb(df).sort_values("transaction_id").reset_index(drop=True)
    for col in FEATURES:
        diff = np.abs(online[col].to_numpy(dtype=float) - offline[col].to_numpy(dtype=float))
        assert diff.max() < 1e-6, f"{col} max diff {diff.max()}"
