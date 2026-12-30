"""Replay transactions through the streaming engine + drift check.

Simulates a distribution shift in the second half (amounts x3) to show the
drift detector firing and the retraining trigger.
"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fraud.data_gen import generate_transactions
from fraud.drift import drift_report
from fraud.features import FEATURES, StreamingFeatureEngine
from fraud.model import load_current

if __name__ == "__main__":
    df = generate_transactions(n=20000, seed=7)
    version, bundle, metrics = load_current()
    engine = StreamingFeatureEngine()
    amounts, scores = [], []
    for i, row in enumerate(df.to_dict("records")):
        if i >= len(df) // 2:
            row = {**row, "amount": row["amount"] * 3}  # injected shift
        feats = engine.process(row)
        X = pd.DataFrame([[feats[f] for f in FEATURES]], columns=FEATURES)
        amounts.append(row["amount"])
        scores.append(float(bundle["model"].predict_proba(X)[0, 1]))
    half = len(df) // 2
    print("first half :", drift_report(metrics["reference"], amounts[:half], scores[:half]))
    print("second half:", drift_report(metrics["reference"], amounts[half:], scores[half:]))
