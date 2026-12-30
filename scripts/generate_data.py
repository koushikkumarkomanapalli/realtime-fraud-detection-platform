"""Generate synthetic transactions to data/transactions.csv"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fraud.data_gen import generate_transactions
from fraud.quality import check_transactions

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
    df = generate_transactions(n=n)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/transactions.csv", index=False)
    print(check_transactions(df))
    print(f"wrote data/transactions.csv rows={len(df)} fraud_rate={df.label.mean():.4f}")
