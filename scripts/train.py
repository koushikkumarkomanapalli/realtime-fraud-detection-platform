"""Train baseline + model, save versioned artifacts and metrics."""
import json, os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fraud.data_gen import generate_transactions
from fraud.model import train
from fraud.quality import check_transactions

if __name__ == "__main__":
    if os.path.exists("data/transactions.csv"):
        df = pd.read_csv("data/transactions.csv", parse_dates=["timestamp"])
    else:
        df = generate_transactions()
    print("quality:", check_transactions(df))
    metrics = train(df)
    print(json.dumps({k: metrics[k] for k in
          ["version", "rows", "fraud_rate", "baseline", "model"]}, indent=2))
