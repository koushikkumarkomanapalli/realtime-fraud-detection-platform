# Real-Time Fraud Detection Platform

Streams transactions, computes behavioural features in real time, scores each
transaction through an API, and retrains when data drift is detected.
Local-first and free to run; the Google Cloud mapping is documented in
[docs/gcp-mapping.md](docs/gcp-mapping.md) and the design in
[docs/design.md](docs/design.md).

## What it does
- Synthetic transaction generator with behavioural fraud patterns
  (large amounts vs user norm, night activity, unfamiliar merchants).
- Streaming feature engine: per-user counts, amount ratios, 1-hour windows,
  time since last transaction, merchant familiarity.
- Online feature store: SQLite by default, in-memory option, Redis when
  `REDIS_URL` is set.
- Offline SQL features with DuckDB window functions (BigQuery-style SQL),
  with an automated offline/online consistency test.
- Logistic-regression baseline and gradient-boosting model (scikit-learn fallback), evaluated on a
  time-ordered held-out set with PR AUC. TensorFlow training script included
  for CPU/GPU/TPU (`scripts/train_tensorflow.py`).
- FastAPI scoring API with model version in every response.
- Drift detection (PSI) with retraining trigger, versioned models, rollback.
- Data-quality checks and a load test that measures actual TPS and p95 latency.

## Quick start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/generate_data.py      # data/transactions.csv
python scripts/train.py              # artifacts/model_v1.pkl + metrics
python -m pytest tests/ -q
PYTHONPATH=src uvicorn fraud.api:app --port 8000
curl -X POST localhost:8000/score -H 'Content-Type: application/json' -d '{
  "transaction_id": "t1", "user_id": "user_0001",
  "timestamp": "2026-03-01T03:00:00", "amount": 999.0,
  "merchant_category": "crypto"}'
python scripts/load_test.py          # measured TPS + p95 latency
python scripts/stream_simulator.py   # drift detection demo
python scripts/retrain.py            # train new version
python scripts/retrain.py rollback   # revert to previous version
```

## Measured results (local run)
Synthetic data, 60,000 transactions, fraud rate 1.70%,
time-ordered split (48,000 train / 12,000 test).
Both models use the same behavioral features.

- Logistic regression baseline: PR AUC 0.445
- HistGradientBoosting (scikit-learn fallback for TensorFlow): PR AUC 0.446, ROC AUC 0.905
- Load test: 600 requests, concurrency 20, 89.2 requests/second, p95 291.09 ms (in-process ASGI, local CPU, in-memory online store, no network)
- Tests: 8 passed, including offline/online feature consistency

Synthetic data: results prove pipeline and measurement, not real-world
fraud performance. TensorFlow was not installed in the build environment;
`scripts/train_tensorflow.py` is the equivalent TensorFlow/Keras path.

## TensorFlow / TPU
```bash
pip install -r requirements-tensorflow.txt
python scripts/train_tensorflow.py   # CPU locally; TPU on Colab/Vertex AI
```
The script detects the device it actually runs on and prints measured
training time and held-out PR AUC for that device.

## Layout
```
src/fraud/     data_gen, features, store, quality, model, drift, api
scripts/       generate_data, train, load_test, stream_simulator,
               retrain, train_tensorflow
tests/         feature, consistency, model/drift, API tests
docs/          design.md, gcp-mapping.md
terraform/     Pub/Sub, BigQuery, Artifact Registry, Cloud Run skeleton
```
