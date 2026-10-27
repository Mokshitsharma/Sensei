variable "aws_region" {
  type        = string
  description = "AWS region (Mumbai, close to NSE users)"
  default     = "ap-south-1"
}

variable "project_name" {
  type    = string
  default = "sensei"
}

variable "environment" {
  type    = string
  default = "staging"
}

variable "image_tag" {
  type        = string
  description = "Immutable image tag in ECR (git SHA), set by CI"
  default     = "latest-build"
}

variable "container_port" {
  type    = number
  default = 8000
}

variable "task_cpu" {
  type        = number
  description = "Fargate task vCPU units (1024 = 1 vCPU), shared by API + worker"
  default     = 1024
}

variable "task_memory" {
  type        = number
  description = "Fargate task memory (MiB); torch + SB3 + sklearn models need ~2-3 GB"
  default     = 4096
}

variable "allowed_origins" {
  type        = string
  description = "CORS allowlist for the API (comma-separated)"
  default     = "https://sensei-ai.vercel.app"
}

variable "certificate_arn" {
  type        = string
  description = "ACM certificate for HTTPS on the ALB; empty = HTTP only (testing)"
  default     = ""
}

variable "scheduler_token_for_eventbridge" {
  type        = string
  description = "Token EventBridge sends as X-Scheduler-Token; must equal the Secrets Manager value. Pass via TF_VAR_..., never commit."
  sensitive   = true
  default     = "set-me-via-TF_VAR"
}

variable "alert_email" {
  type        = string
  description = "Email for alarms and budget notifications (empty = no subscription)"
  default     = ""
}

variable "monthly_budget_usd" {
  type    = string
  default = "60"
}
