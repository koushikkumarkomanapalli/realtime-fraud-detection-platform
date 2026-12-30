import pandas as pd
from fraud.data_gen import generate_transactions
from fraud.features import FEATURES, StreamingFeatureEngine
from fraud.quality import check_transactions

def test_generator_quality():
    df = generate_transactions(n=2000, seed=1)
    q = check_transactions(df)
    assert q["ok"], q
    assert 0 < df["label"].mean() < 0.2

def test_streaming_features_no_leakage_first_txn():
    engine = StreamingFeatureEngine()
    feats = engine.process({"user_id": "u1", "merchant_category": "grocery",
                            "amount": 50.0, "timestamp": "2026-01-01T10:00:00"})
    assert set(feats) == set(FEATURES)
    assert feats["user_prior_count"] == 0
    assert feats["txn_count_1h"] == 0
    feats2 = engine.process({"user_id": "u1", "merchant_category": "grocery",
                             "amount": 500.0, "timestamp": "2026-01-01T10:30:00"})
    assert feats2["user_prior_count"] == 1
    assert feats2["txn_count_1h"] == 1
    assert feats2["amount_ratio_to_user_mean"] == 10.0
