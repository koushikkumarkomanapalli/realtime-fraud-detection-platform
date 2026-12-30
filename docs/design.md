# Design: Real-Time Fraud Detection Platform

## Customer problem
Score transactions in real time with behavioral features, keep offline training
features consistent with online serving features, and detect drift before model
quality drops. Data here is synthetic; results show the method works, not
production performance.

## Architecture (local)
Synthetic transaction stream -> streaming feature computation -> online store
(Redis, or in-memory locally) -> FastAPI scoring API. Offline features are
computed with SQL (SQLite locally, BigQuery in cloud). Logistic regression
baseline and a neural model train on the same behavioral features with a
time-based split. Drift is monitored with population stability index; crossing
the threshold triggers retraining, with rollback to the previous version.

## Kafka/Spark versus Pub/Sub/Dataflow
- Kafka + Spark Structured Streaming: portable, runs anywhere, full control of
  partitioning and state, but the team operates brokers, checkpoints, and
  upgrades. Good local and multi-cloud story.
- Pub/Sub + Dataflow: managed ingestion and stream processing on GCP, less
  operations, native BigQuery/Vertex AI integration, but GCP-specific and
  cost depends on streaming worker uptime.
- This repo runs the local simulation by default and ships Kafka producer,
  Spark job, docker-compose, and a Terraform skeleton for the GCP version, so
  the trade-off can be discussed from working code paths.

## Cost
Local run is free. GCP demo cost is mainly always-on Dataflow workers and
Cloud Run requests; deploy briefly with a billing alert, then tear down.

## Failure handling
Data-quality checks on scoring inputs, drift threshold with retraining trigger,
model version rollback, and load-tested API latency budget.
