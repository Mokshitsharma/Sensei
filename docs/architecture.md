# Sensei System Design & Architecture

## 1. System Overview
Sensei decouples real-time analytical serving from heavy model computation and time-series ingestion. It separates Web, API, Background Worker, and EventBridge Scheduler roles to provide predictable low-latency signal viewing while supporting compute-heavy ensemble inference.

---

## 2. Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Clients ["Client Applications"]
        UI["Streamlit UI (Port 8501)"]
        WEB["Next.js Web Client"]
    end

    subgraph APISuite ["FastAPI Analytical Core"]
        AUTH["Clerk JWT Authentication"]
        CACHE["Stale-While-Revalidate LRU Cache\n(Single-Flight In-Memory)"]
        CB["Circuit Breaker & Provider Fallback"]
        ROUTE["/v1/signals /v1/paper-trading"]
    end

    subgraph AsyncWorker ["Background Analysis Worker"]
        QUEUE["Analysis Job Queue (Redis/DuckDB)"]
        PIPE["Ensemble Pipeline (RF, LSTM, TCN, HMM, PPO)"]
        SHAP["SHAP Tree & Kernel Attributions"]
    end

    subgraph Storage ["Data Tier"]
        DUCK[("DuckDB Warehouse (market.duckdb)")]
        S3[("S3 Model Checkpoints & Daily Backtest Runs")]
    end

    subgraph Ingestion ["Scheduled Ingestion"]
        CRON["AWS EventBridge (Daily NSE Close)"]
        INGEST["ETL Ingestion Script (scripts/ingest.py)"]
        YAHOO["Yahoo Finance API"]
    end

    UI --> AUTH --> ROUTE
    WEB --> AUTH --> ROUTE
    ROUTE --> CACHE
    CACHE -->|Miss / Stale| QUEUE
    QUEUE --> PIPE --> SHAP
    PIPE --> DUCK
    CRON --> INGEST --> YAHOO
    INGEST --> DUCK
    S3 -->|Boot Hash Check| PIPE
```

---

## 3. Reliability & Caching Architecture
- **Stale-While-Revalidate with Single-Flight:**
  When a signal computation exceeds its 15-minute TTL, the first requesting thread acquires a single-flight mutex and launches the background analysis worker. Concurrent callers immediately receive the cached stale signal with a header `X-Cache: STALE`, completely preventing 240-second cache stampedes.
- **Circuit Breaker on Yahoo Finance:**
  Trips after 3 consecutive timeouts (5s threshold). While open, the system serves the latest cached price history from `market.duckdb` with an "Offline Data" notification banner.

---

## 4. Failure Mode Matrix

| Failure Mode | Impact | Recovery / Graceful Degradation |
|---|---|---|
| **Yahoo Finance Outage / Rate Limit (429)** | Real-time live quotes unavailable. | Falls back seamlessly to DuckDB historical warehouse snapshot; marks quotes as cached. |
| **Model Checkpoint Missing / Corrupted** | High-level ensemble inference fails. | Hash verification detects mismatch; falls back to pure Technical Indicator rule engine. |
| **Analysis Worker Crash** | In-flight analysis job fails. | Status polling endpoint reports `FAILED`; retry with exponential backoff; worker supervisor restarts process. |

---

## 5. Capacity & Operational Cost (AWS)
- **API Throughput:** 120 req/sec on warm cache; p95 latency < 15 ms.
- **Compute Cost (AWS):**
  - ECS Fargate (0.5 vCPU, 1 GB RAM): ~$15/month.
  - EventBridge Scheduled Rule: $0.00 (free tier).
  - S3 Model Storage (< 500 MB): ~$0.02/month.
  - Total operational AWS cost: **~$15 - $20 / month**.
