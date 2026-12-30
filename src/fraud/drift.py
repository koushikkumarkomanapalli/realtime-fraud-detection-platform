"""Drift detection (PSI) and retraining trigger."""
from __future__ import annotations
import numpy as np

def psi(reference_deciles, values, eps=1e-4) -> float:
    """Population Stability Index of `values` vs reference deciles."""
    edges = np.unique(np.asarray(reference_deciles, dtype=float))
    edges[0], edges[-1] = -np.inf, np.inf
    counts, _ = np.histogram(values, bins=edges)
    actual = counts / max(len(values), 1)
    expected = np.full(len(actual), 1.0 / len(actual))
    actual = np.clip(actual, eps, None)
    expected = np.clip(expected, eps, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))

def drift_report(reference: dict, amounts, scores, threshold=0.2) -> dict:
    amount_psi = psi(reference["amount_deciles"], np.asarray(amounts, dtype=float))
    score_psi = psi(reference["score_deciles"], np.asarray(scores, dtype=float))
    triggered = bool(amount_psi > threshold or score_psi > threshold)
    return {"amount_psi": amount_psi, "score_psi": score_psi,
            "threshold": threshold, "retrain_triggered": triggered}
