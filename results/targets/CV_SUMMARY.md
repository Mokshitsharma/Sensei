## Price targets: results

### Tuning

| h | unique trials | best CV logloss (k=1) | best trial |
|---|---|---|---|
| 1 | 25 (29 total) | 0.59853 | 28 |
| 5 | 25 (25 total) | 0.61355 | 16 |
| 10 | 25 (25 total) | 0.61958 | 9 |
| 21 | 25 (25 total) | 0.61892 | 22 |

### Thresholds per (side, k) on CV (80% target, n ≥ max(200, 0.1% of rows))

| h | up 0.5 | up 1.0 | up 1.5 | up 2.0 | dn 0.5 | dn 1.0 | dn 1.5 | dn 2.0 |
|---|---|---|---|---|---|---|---|---|
| 1 | P≥0.77: 80.5%, cov 7.9% | not reachable (base 33.4%) | not reachable (base 16.7%) | not reachable (base 8.7%) | P≥0.78: 81.9%, cov 0.1% | not reachable (base 29.3%) | not reachable (base 14.6%) | not reachable (base 7.5%) |
| 5 | not reachable (base 63.9%) | not reachable (base 35.2%) | not reachable (base 18.4%) | not reachable (base 9.6%) | not reachable (base 56.9%) | not reachable (base 29.9%) | not reachable (base 15.4%) | not reachable (base 8.1%) |
| 10 | P≥0.79: 80.9%, cov 0.8% | not reachable (base 37.2%) | not reachable (base 19.6%) | not reachable (base 10.1%) | not reachable (base 57.0%) | not reachable (base 30.0%) | not reachable (base 15.5%) | not reachable (base 8.1%) |
| 21 | P≥0.79: 82.8%, cov 1.0% | not reachable (base 39.7%) | not reachable (base 21.3%) | not reachable (base 11.0%) | not reachable (base 56.2%) | not reachable (base 29.3%) | not reachable (base 14.9%) | not reachable (base 7.7%) |

### CV (CPCV out-of-fold, pre-test)

#### A: touch target (published only; k ≥ 0.5σ by construction)

| h | n | coverage | win rate | best baseline | edge (95% CI) | avg k (σ√h) | avg distance |
|---|---|---|---|---|---|---|---|
| 1 (1D) | 16356 | 8.0% | 80.5% | 64.8% | +15.7 (+14.7, +16.6) | 0.50 | 0.7% |
| 5 (1W) | 0 | 0% | nothing published | – | – | – | – |
| 10 (2W) | 1557 | 0.8% | 80.9% | 65.7% | +15.1 (+9.7, +19.7) | 0.50 | 2.1% |
| 21 (1M) | 1945 | 1.0% | 82.8% | 68.1% | +14.7 (+11.1, +17.8) | 0.50 | 3.0% |

#### B: close within ±X of the median price (headline: |distance| ≥ 0.5σ√h)

| h | X | n | win rate | best baseline | edge (95% CI) | avg distance (σ√h) |
|---|---|---|---|---|---|---|
| 1 (1D) | 0.005 | 73 | 54.8% | 53.4% | +1.4 (-4.3, +5.9) | 7.49 |
| 1 (1D) | 0.01 | 73 | 79.5% | 78.8% | +0.7 (-4.3, +5.4) | 7.49 |
| 1 (1D) | 0.02 | 73 | 90.4% | 91.1% | -0.7 (-3.1, +0.0) | 7.49 |
| 5 (1W) | 0.005 | 1918 | 11.3% | 11.7% | -0.4 (-1.5, +0.1) | 1.06 |
| 5 (1W) | 0.01 | 1918 | 22.6% | 22.5% | +0.2 (-0.4, +0.7) | 1.06 |
| 5 (1W) | 0.02 | 1918 | 45.4% | 45.2% | +0.2 (-0.4, +1.0) | 1.06 |
| 10 (2W) | 0.005 | 6194 | 8.8% | 8.8% | -0.0 (-0.2, +0.1) | 0.75 |
| 10 (2W) | 0.01 | 6194 | 17.3% | 17.3% | -0.1 (-0.3, +0.1) | 0.75 |
| 10 (2W) | 0.02 | 6194 | 33.8% | 33.8% | -0.0 (-0.4, +0.2) | 0.75 |
| 21 (1M) | 0.005 | 19056 | 5.5% | 5.5% | +0.0 (-0.1, +0.1) | 0.69 |
| 21 (1M) | 0.01 | 19056 | 10.5% | 10.5% | +0.0 (-0.1, +0.1) | 0.69 |
| 21 (1M) | 0.02 | 19056 | 21.0% | 21.0% | -0.0 (-0.2, +0.2) | 0.69 |

#### C: close inside the conformal range (80% target on CV)

| h | n | win rate | same-width flat range | edge (95% CI) | avg width | width (σ√h) |
|---|---|---|---|---|---|---|
| 1 (1D) | 204355 | 80.0% | 80.0% | -0.0 (-0.1, +0.0) | 4.5% | 2.64 |
| 5 (1W) | 204123 | 80.0% | 79.9% | +0.1 (-0.1, +0.2) | 10.4% | 2.78 |
| 10 (2W) | 203833 | 80.0% | 79.6% | +0.4 (+0.1, +0.7) | 14.8% | 2.79 |
| 21 (1M) | 203199 | 80.0% | 79.0% | +1.0 (+0.3, +1.6) | 21.9% | 2.83 |
