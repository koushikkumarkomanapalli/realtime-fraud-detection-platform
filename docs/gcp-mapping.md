# GCP Mapping

| Local component | Google Cloud equivalent | Notes |
|---|---|---|
| Synthetic generator / replay | Pub/Sub topic + publisher | Transactions as events |
| Streaming feature engine | Dataflow (Apache Beam) streaming job | Stateful per-user windows, 1h aggregations |
| Online store (SQLite/Redis) | Vertex AI Feature Store online serving, or Memorystore Redis | Low-latency feature reads |
| Offline SQL features (DuckDB) | BigQuery | Same window-function SQL; partition by date, cluster by user_id |
| Training script | Vertex AI Pipelines + custom training job | Baseline + model, PR AUC gate before registration |
| TensorFlow TPU script | Vertex AI training with TPU, or Colab TPU | Measure training time on the actual device |
| Model registry (versioned files) | Vertex AI Model Registry | Version, metrics, rollback by alias |
| FastAPI service | Cloud Run | Autoscaling scoring API, min instances 0 for cost |
| Drift check | Vertex AI Model Monitoring / scheduled Dataflow job | PSI on amount/score, alert + retrain pipeline trigger |
| Terraform skeleton | Terraform google provider | See ../terraform/ |

## BigQuery offline feature SQL
The DuckDB query in `src/fraud/features.py` uses standard window functions.
In BigQuery, replace `epoch(ts)` with `UNIX_SECONDS(ts)`, `ln` with `LN`,
and the 1-hour self-join with a window `RANGE BETWEEN 3600 PRECEDING`
frame or a Dataflow-computed feature table joined on transaction_id.

## Deployment order for a short demo
1. Create project, set billing budget alert.
2. `terraform apply` (Pub/Sub topic, BigQuery dataset, Cloud Run service,
   Artifact Registry) - review variables first.
3. Load offline features to BigQuery, train via Vertex AI Pipelines.
4. Deploy scoring container to Cloud Run, run load test, record TPS/p95.
5. `terraform destroy` when done.
