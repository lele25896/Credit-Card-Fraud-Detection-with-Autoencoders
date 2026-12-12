# Short-lived GKE Autopilot cluster for the load test. Applied and destroyed by hand, never by CI:
# it has its own folder and state so that deploy.yml (terraform apply on main) cannot create it.
terraform {
  required_providers {
    google = { source = "hashicorp/google", version = "~> 5.0" }
  }

  backend "gcs" {
    bucket = "fraud-detector-499714-tfstate"
    prefix = "gke"
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

resource "google_project_service" "gke" {
  for_each           = toset(["compute.googleapis.com", "container.googleapis.com"])
  service            = each.key
  disable_on_destroy = false
}

resource "google_container_cluster" "fraud" {
  name                = var.cluster_name
  location            = var.region
  enable_autopilot    = true
  deletion_protection = false # destroyed the same day
  depends_on          = [google_project_service.gke]
}
