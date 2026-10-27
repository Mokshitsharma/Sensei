# Signal-pipeline latency benchmark

Ticker HDFCBANK.NS, 497 daily rows, 5 repeats, Intel64 Family 6 Model 142 Stepping 9, GenuineIntel (4 logical CPUs). Scope: run_signal_pipeline only; excludes network fetches, FinBERT news, fundamentals.

| Path | n | p50 (s) | p95 (s) | min (s) | max (s) |
|---|---|---|---|---|---|
| cold (model cache empty) | 5 | 0.41 | 0.67 | 0.38 | 0.73 |
| warm (model cache populated) | 5 | 0.20 | 0.21 | 0.19 | 0.21 |

Median per-repeat speed-up (cold / warm): 2.0x.
