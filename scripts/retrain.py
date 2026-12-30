"""Retrain on fresh data (new version) or roll back.

Usage:
  python scripts/retrain.py           # train new version, becomes current
  python scripts/retrain.py rollback  # revert to previous version
"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fraud.data_gen import generate_transactions
from fraud.model import rollback, train

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "rollback":
        print("rolled back to version", rollback())
    else:
        df = generate_transactions(seed=123)  # fresh window of data
        m = train(df)
        print(f"trained version {m['version']} pr_auc={m['model']['pr_auc']:.4f}")
