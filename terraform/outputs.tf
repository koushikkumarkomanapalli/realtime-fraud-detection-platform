output "pubsub_topic" { value = google_pubsub_topic.transactions.name }
output "bigquery_dataset" { value = google_bigquery_dataset.fraud.dataset_id }
output "scoring_url" { value = google_cloud_run_v2_service.scoring.uri }
