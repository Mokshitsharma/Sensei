# Signal-pipeline latency benchmark

Ticker HDFCBANK.NS, 497 daily rows, 5 repeats, Intel64 Family 6 Model 142 Stepping 9, GenuineIntel (4 logical CPUs). Scope: run_signal_pipeline only; excludes network fetches, FinBERT news, fundamentals.

| Path | n | p50 (s) | p95 (s) | min (s) | max (s) |
|---|---|---|---|---|---|
| cold (model cache empty) | 5 | 0.39 | 0.52 | 0.32 | 0.54 |
| warm (model cache populated) | 5 | 0.19 | 0.32 | 0.17 | 0.35 |

Median per-repeat speed-up (cold / warm): 2.0x.
