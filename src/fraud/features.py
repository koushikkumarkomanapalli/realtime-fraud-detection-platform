"""Streaming feature computation.

One feature definition, two execution paths:
- StreamingFeatureEngine: per-transaction, stateful, used by the API.
- offline_features_duckdb: SQL over history, used for training data.
tests/test_consistency.py verifies both paths agree.
"""
from __future__ import annotations
import math
from collections import defaultdict, deque
import pandas as pd

FEATURES = ["amount", "log_amount", "hour", "is_night", "user_prior_count",
            "user_prior_amount_mean", "amount_ratio_to_user_mean",
            "seconds_since_last_txn", "merchant_prior_count",
            "user_merchant_prior_count", "txn_count_1h", "amount_sum_1h"]

class StreamingFeatureEngine:
    """Computes features from prior transactions only (no label leakage)."""
    def __init__(self):
        self.user_count = defaultdict(int)
        self.user_amount_sum = defaultdict(float)
        self.user_last_ts = {}
        self.merchant_count = defaultdict(int)
        self.user_merchant_count = defaultdict(int)
        self.user_window = defaultdict(deque)  # (epoch_seconds, amount)

    def process(self, txn: dict) -> dict:
        ts = pd.Timestamp(txn["timestamp"])
        epoch = ts.timestamp()
        user, merchant, amount = txn["user_id"], txn["merchant_category"], float(txn["amount"])
        prior = self.user_count[user]
        prior_mean = self.user_amount_sum[user] / prior if prior else amount
        window = self.user_window[user]
        while window and window[0][0] <= epoch - 3600:
            window.popleft()
        feats = {
            "amount": amount,
            "log_amount": math.log1p(amount),
            "hour": float(ts.hour),
            "is_night": 1.0 if (ts.hour < 5 or ts.hour >= 23) else 0.0,
            "user_prior_count": float(prior),
            "user_prior_amount_mean": float(prior_mean),
            "amount_ratio_to_user_mean": float(amount / prior_mean) if prior_mean else 1.0,
            "seconds_since_last_txn": float(min(epoch - self.user_last_ts[user], 7 * 86400))
                                       if user in self.user_last_ts else float(7 * 86400),
            "merchant_prior_count": float(self.merchant_count[merchant]),
            "user_merchant_prior_count": float(self.user_merchant_count[(user, merchant)]),
            "txn_count_1h": float(len(window)),
            "amount_sum_1h": float(sum(a for _, a in window)),
        }
        # Update state after computing features.
        self.user_count[user] += 1
        self.user_amount_sum[user] += amount
        self.user_last_ts[user] = epoch
        self.merchant_count[merchant] += 1
        self.user_merchant_count[(user, merchant)] += 1
        window.append((epoch, amount))
        return feats

def streaming_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
    engine = StreamingFeatureEngine()
    rows = [engine.process(r) for r in df.to_dict("records")]
    out = pd.DataFrame(rows)
    out["transaction_id"] = df["transaction_id"].values
    out["label"] = df["label"].values
    out["timestamp"] = df["timestamp"].values
    return out

OFFLINE_SQL = """
SELECT
  transaction_id, label, timestamp,
  amount,
  ln(1 + amount) AS log_amount,
  extract(hour FROM timestamp) AS hour,
  CASE WHEN extract(hour FROM timestamp) < 5
         OR extract(hour FROM timestamp) >= 23 THEN 1.0 ELSE 0.0 END AS is_night,
  count(*) OVER w_user - 1 AS user_prior_count,
  coalesce(avg(amount) OVER (PARTITION BY user_id ORDER BY timestamp, transaction_id
             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), amount)
             AS user_prior_amount_mean,
  amount / coalesce(avg(amount) OVER (PARTITION BY user_id ORDER BY timestamp, transaction_id
             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), amount)
             AS amount_ratio_to_user_mean,
  least(coalesce(epoch(timestamp) - epoch(lag(timestamp) OVER w_user), 604800), 604800)
             AS seconds_since_last_txn,
  count(*) OVER w_merchant - 1 AS merchant_prior_count,
  count(*) OVER w_user_merchant - 1 AS user_merchant_prior_count,
  (SELECT count(*) FROM txns p WHERE p.user_id = t.user_id
     AND p.timestamp > t.timestamp - INTERVAL 1 HOUR AND p.timestamp < t.timestamp)
             AS txn_count_1h,
  (SELECT coalesce(sum(amount), 0) FROM txns p WHERE p.user_id = t.user_id
     AND p.timestamp > t.timestamp - INTERVAL 1 HOUR AND p.timestamp < t.timestamp)
             AS amount_sum_1h
FROM txns t
WINDOW
  w_user AS (PARTITION BY user_id ORDER BY timestamp, transaction_id
             ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
  w_merchant AS (PARTITION BY merchant_category ORDER BY timestamp, transaction_id
             ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
  w_user_merchant AS (PARTITION BY user_id, merchant_category
             ORDER BY timestamp, transaction_id
             ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
ORDER BY timestamp, transaction_id
"""

def offline_features_duckdb(df: pd.DataFrame) -> pd.DataFrame:
    """Offline SQL features. Locally DuckDB; the same window-function SQL
    maps to BigQuery (see docs/gcp-mapping.md)."""
    import duckdb
    con = duckdb.connect()
    con.register("txns", df)
    out = con.execute(OFFLINE_SQL).df()
    con.close()
    return out
