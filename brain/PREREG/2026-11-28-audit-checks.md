# Phase 1 audit checks: pass/fail rules (recorded 2026-11-28)

The thresholds come from the Sensei v3 brief (2026-11-28) and were coded into the scripts before their first run. This file was written after the first run, so it is a record, not a pre-registration in the strict sense; no threshold was changed after seeing a result.

These are rules for checks of existing results, not a strategy experiment. They add no trial to any research question.

1. **Independent re-computation** (`audit/recompute.py`): for each randomly picked rebalance of a saved ledger, the net excess return recomputed from NSE bhavcopy prices, itemised costs and the same-day equal-weight universe must be within 0.05 percentage points of the ledger. Any larger difference is a FAIL; a FAIL is labelled a data defect only when its window spans an NSE session missing from Sensei's own calendar.
2. **Shuffled labels**: with training labels permuted within each date, both the mean daily rank IC and the mean top-5 gross excess per rebalance must have 95% CIs (circular block bootstrap) that include 0. Otherwise FAIL.
3. **Extra lag**: every feature lagged one more trading day. Reported only (shrinks / vanishes / does not shrink).
4. **Random canary**: a N(0,1) feature's gain share in the selection model must be below the average feature's share (1 / pool size) in every fold. Otherwise FAIL.
5. **Timestamps**: label windows start after the feature date; perturbing prices after day k must leave every price and macro feature on days <= k unchanged; news features use strictly earlier dates. Any violation is a FAIL.
6. **Deflated Sharpe**: reported for every ranking trial with the trial count of its research question. It does not replace or relax the eligibility rules in `brain/ACCURACY-PREREG.md`.

Status: frozen when approved (Telegram approval is not built yet; Phase 5).
