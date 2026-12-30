"""Data-quality checks run before training and on streamed batches."""
from __future__ import annotations
import pandas as pd

REQUIRED = ["transaction_id", "user_id", "timestamp", "amount", "merchant_category"]

def check_transactions(df: pd.DataFrame) -> dict:
    issues = []
    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        return {"ok": False, "issues": [f"missing columns: {missing_cols}"], "rows": len(df)}
    if df[REQUIRED].isna().any().any():
        issues.append("null values in required columns")
    if (df["amount"] <= 0).any():
        issues.append("non-positive amounts")
    dup = int(df["transaction_id"].duplicated().sum())
    if dup:
        issues.append(f"{dup} duplicate transaction_id values")
    if not df["timestamp"].is_monotonic_increasing:
        issues.append("timestamps not sorted")
    result = {"ok": not issues, "issues": issues, "rows": int(len(df)),
              "duplicate_ids": dup,
              "amount_mean": float(df["amount"].mean()) if len(df) else 0.0}
    if "label" in df.columns and len(df):
        result["fraud_rate"] = float(df["label"].mean())
    return result
