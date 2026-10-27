# Security Policy & Threat Model — Sensei

## 1. Overview & Disclaimer
**EDUCATIONAL USE ONLY — NOT FINANCIAL ADVICE.**
Sensei is an open educational equity analytics and algorithmic signal exploration platform. Nothing produced by the models, APIs, or interfaces constitutes investment advice or financial recommendations.

---

## 2. Protected Assets & Trust Boundaries

| Asset | Sensitivity | Protection Mechanism |
|---|---|---|
| **User Paper-Trading Portfolios & Trades** | High | Clerk JWT authorization; strict ownership enforcement (`WHERE user_id = :caller_id`). |
| **Market Data Store (`market.duckdb`)** | High | Ticker allowlist (NSE Nifty 50); read-only queries from API worker; ingestion isolated to scheduler. |
| **Model Checkpoints (`models/*.pt`, `*.pkl`)** | Critical | SHA-256 integrity verification (`scripts/hash_models.py`) before inference loading. |
| **Outbound Data Provider APIs (Yahoo / News)** | Medium | Circuit breaker, safe timeout caps (10s), request size bounds (1 MB), strict hostname allowlist (no SSRF). |

---

## 3. Threat Model & Mitigations

| Threat | Attack Vector | Mitigation in Sensei | Test Verification |
|---|---|---|---|
| **Server-Side Request Forgery (SSRF)** | Attacker submits arbitrary URL to news sentiment or fundamentals parser. | Strict domain allowlist (`query1.finance.yahoo.com`, `news.google.com`); no user-supplied outbound URLs. | `tests/test_etl.py` |
| **Insecure Deserialization / Model Tampering** | Attacker tampers with PyTorch or Pickle model file. | Pre-boot SHA-256 hash comparison against signed `models/manifest.json`. Execution halted on mismatch. | `scripts/hash_models.py` |
| **Horizontal Privilege Escalation (IDOR)** | User A reads or submits paper trades on User B's portfolio. | JWT subject identity bound to all database operations; user ID never accepted from unverified request parameters. | `api/routes/paper_trading.py` |
| **Denial of Service (Cache Stampede)** | Multiple requests trigger heavy 240s model pipeline recomputation simultaneously. | Single-flight stale-while-revalidate locking pattern in model cache; bounded concurrency worker pool. | `src/pipeline/signal_pipeline.py` |
| **Lookahead Data Leakage** | Feature computation shifts future prices into past signal scoring. | Zero-lookahead invariant: rolling windows strictly causal (`shift(1)` on targets); verified via permutation testing. | `tests/test_walkforward.py` |

---

## 4. Vulnerability Reporting
Please report vulnerabilities privately to `security@sensei-finance.org`.
