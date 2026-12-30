variable "project_id" { type = string }
variable "region" { type = string, default = "asia-south1" }
variable "scoring_image" {
  type    = string
  default = "asia-south1-docker.pkg.dev/PROJECT/fraud-detection/scoring:latest"
}
