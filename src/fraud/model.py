"""Training: logistic-regression baseline vs gradient-boosting model.

Local fallback note: TensorFlow is not required locally. The production
model here is scikit-learn HistGradientBoosting; scripts/train_tensorflow.py
contains the equivalent TensorFlow/Keras training path for CPU/GPU/TPU.
Both use identical features and the same held-out split.
"""
from __future__ import annotations
import json, os, pickle, time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .features import FEATURES, offline_features_duckdb

def train(df: pd.DataFrame, artifacts_dir="artifacts", version=None) -> dict:
    feats = offline_features_duckdb(df)
    split = int(len(feats) * 0.8)  # time-ordered split, no shuffling
    train_df, test_df = feats.iloc[:split], feats.iloc[split:]
    X_train, y_train = train_df[FEATURES].to_numpy(dtype=float), train_df["label"]
    X_test, y_test = test_df[FEATURES].to_numpy(dtype=float), test_df["label"]

    t0 = time.perf_counter()
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    baseline.fit(X_train, y_train)
    baseline_seconds = time.perf_counter() - t0
    baseline_pr = average_precision_score(y_test, baseline.predict_proba(X_test)[:, 1])

    t0 = time.perf_counter()
    model = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05,
                                           max_depth=3, min_samples_leaf=40, random_state=42)
    weights = np.where(y_train == 1, len(y_train) / max(2 * y_train.sum(), 1), 1.0)
    model.fit(X_train, y_train, sample_weight=weights)
    model_seconds = time.perf_counter() - t0
    scores = model.predict_proba(X_test)[:, 1]
    metrics = {
        "rows": int(len(df)), "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "fraud_rate": float(df["label"].mean()),
        "test_fraud_rate": float(y_test.mean()),
        "baseline": {"model": "logistic_regression",
                     "pr_auc": float(baseline_pr),
                     "train_seconds_cpu": baseline_seconds},
        "model": {"model": "hist_gradient_boosting (scikit-learn fallback)",
                  "pr_auc": float(average_precision_score(y_test, scores)),
                  "roc_auc": float(roc_auc_score(y_test, scores)),
                  "train_seconds_cpu": model_seconds},
        "features": FEATURES,
    }
    os.makedirs(artifacts_dir, exist_ok=True)
    if version is None:
        existing = [f for f in os.listdir(artifacts_dir) if f.startswith("model_v")]
        version = len(existing) + 1
    path = os.path.join(artifacts_dir, f"model_v{version}.pkl")
    with open(path, "wb") as f:
        pickle.dump({"model": model, "baseline": baseline, "features": FEATURES}, f)
    metrics["version"] = version
    metrics["model_path"] = path
    # Reference score/amount distributions for drift detection.
    metrics["reference"] = {
        "score_deciles": np.quantile(scores, np.linspace(0, 1, 11)).tolist(),
        "amount_deciles": np.quantile(test_df["amount"], np.linspace(0, 1, 11)).tolist(),
    }
    with open(os.path.join(artifacts_dir, f"metrics_v{version}.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(artifacts_dir, "current_version.txt"), "w") as f:
        f.write(str(version))
    return metrics

def load_current(artifacts_dir="artifacts"):
    with open(os.path.join(artifacts_dir, "current_version.txt")) as f:
        version = int(f.read().strip())
    with open(os.path.join(artifacts_dir, f"model_v{version}.pkl"), "rb") as f:
        bundle = pickle.load(f)
    with open(os.path.join(artifacts_dir, f"metrics_v{version}.json")) as f:
        metrics = json.load(f)
    return version, bundle, metrics

def rollback(artifacts_dir="artifacts") -> int:
    """Point current_version back to the previous model version."""
    with open(os.path.join(artifacts_dir, "current_version.txt")) as f:
        current = int(f.read().strip())
    if current <= 1:
        raise ValueError("no previous version to roll back to")
    previous = current - 1
    if not os.path.exists(os.path.join(artifacts_dir, f"model_v{previous}.pkl")):
        raise ValueError(f"model_v{previous}.pkl not found")
    with open(os.path.join(artifacts_dir, "current_version.txt"), "w") as f:
        f.write(str(previous))
    return previous
