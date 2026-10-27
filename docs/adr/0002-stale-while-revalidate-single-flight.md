# ADR 0002: Stale-While-Revalidate with Single-Flight Concurrency

## Status
Accepted

## Context
Running full ensemble inference across RF, LSTM, TCN, GaussianHMM, and PPO with SHAP feature attributions on a stock's historical window requires 7 to 30 seconds of CPU compute. Under multiple simultaneous user visits, uncoordinated cache misses trigger a cache stampede that exhausts all CPU cores and hangs the API.

## Options Considered
1. **Synchronous Blocking Cache:**
   - *Rejected:* Multiple concurrent callers block on the slow pipeline; HTTP requests time out (504 Gateway Timeout).
2. **Pre-Computing All Tickers Ahead of Time (Eager Batching):**
   - *Rejected:* Wastes resources on tickers that may not be viewed, requires constant background background processing.
3. **Stale-While-Revalidate with Single-Flight Mutex:**
   - *Selected:* When a cached signal expires, the first request acquires an in-process lock and dispatches the background recalculation. All concurrent callers immediately receive the cached stale signal (<1 ms) with `X-Cache: STALE`. Once the background recalculation completes, the cache is atomically updated.

## Decision
Implement single-flight stale-while-revalidate caching across the model inference and feature pipelines.
