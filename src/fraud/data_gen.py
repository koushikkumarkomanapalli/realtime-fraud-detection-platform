"""Synthetic transaction generator.

Generates public-style card transactions with behavioural fraud patterns:
unusually large amounts, night-time activity, rapid bursts and merchants a
user has not used before. Labels are sampled from a risk score so the task
is learnable but not trivially separable.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

MERCHANTS = ["grocery", "fuel", "restaurant", "ecommerce", "travel",
             "electronics", "pharmacy", "entertainment", "utilities", "crypto"]

def generate_transactions(n: int = 60000, n_users: int = 2000, seed: int = 42,
                          start: str = "2026-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    users = rng.integers(0, n_users, n)
    # Each user has a home merchant preference and typical spend.
    user_mean = rng.lognormal(mean=3.4, sigma=0.55, size=n_users)  # ~30 median
    user_home = rng.integers(0, len(MERCHANTS), n_users)
    minutes = np.sort(rng.integers(0, 60 * 24 * 45, n))  # 45 days
    ts = pd.Timestamp(start) + pd.to_timedelta(minutes, unit="m")
    hour = ts.hour.to_numpy()
    is_night = ((hour < 5) | (hour >= 23)).astype(float)
    home_match = rng.random(n) < 0.62
    merchant_idx = np.where(home_match, user_home[users],
                            rng.integers(0, len(MERCHANTS), n))
    amount = rng.lognormal(mean=np.log(user_mean[users]), sigma=0.55)
    # Latent risk: large vs user norm, night, non-home merchant.
    ratio = amount / user_mean[users]
    logit = (-5.2 + 1.15 * np.log(np.maximum(ratio, 0.05))
             + 1.25 * is_night + 0.85 * (~home_match)
             + 0.55 * (merchant_idx == 9))  # crypto
    p_fraud = 1 / (1 + np.exp(-logit))
    label = (rng.random(n) < p_fraud).astype(int)
    # Fraudulent transactions skew larger / nocturnal in observed data.
    amount = np.where(label == 1, amount * rng.lognormal(0.75, 0.45, n), amount)
    df = pd.DataFrame({
        "transaction_id": [f"txn_{i:07d}" for i in range(n)],
        "user_id": [f"user_{u:04d}" for u in users],
        "timestamp": ts,
        "amount": np.round(amount, 2),
        "merchant_category": [MERCHANTS[i] for i in merchant_idx],
        "label": label,
    })
    return df.sort_values("timestamp").reset_index(drop=True)
