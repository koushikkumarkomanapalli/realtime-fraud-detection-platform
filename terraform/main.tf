# GCP deployment skeleton: Pub/Sub, Dataflow, Cloud Run, BigQuery.
terraform { required_providers { google = { source = "hashicorp/google" } } }
variable "project" { type = string }
variable "region" { type = string, default = "asia-south1" }
provider "google" { project = var.project, region = var.region }
resource "google_pubsub_topic" "transactions" { name = "transactions" }
resource "google_bigquery_dataset" "fraud" { dataset_id = "fraud", location = "AS" }
resource "google_cloud_run_v2_service" "api" {
  name = "fraud-scoring-api"; location = var.region
  template { containers { image = "gcr.io/${var.project}/fraud-api:latest" } }
}
# Dataflow streaming job and Vertex AI pipeline are launched from CI with the
# same feature code; see docs/design.md.
