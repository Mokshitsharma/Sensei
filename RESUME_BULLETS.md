# Résumé bullets (Sensei v3)

Each bullet carries one number taken from a saved script output (source in brackets).

- Built an independent audit for a 58-stock NSE forecasting system that re-derives backtest returns from official NSE bhavcopy files, and used it to find and fix a trading-calendar defect affecting 2.10% of 5-day training windows. [`audit/calendar_check.py` → `audit/out/calendar.json`; `reports/AUDIT.md`]
- Built calibrated price-target probability models (LightGBM, purged and embargoed walk-forward CV, isotonic calibration fitted inside each fold) across 5 horizons and 3 target levels; 36 of 45 models met a pre-registered bar of ECE ≤ 0.03 with positive Brier skill. [`scripts/forecast_run.py cv` → `results/forecast/h*/cv.json`; `reports/FORECAST_ENGINE.md`]
- Built a pre-registered bullish/bearish labelling engine with Deflated-Sharpe trial accounting, automated daily scoring and a GitHub Actions pipeline; its Strong Bullish minus Strong Bearish spread was 0.41% per week on cross-validation (95% CI 0.22% to 0.59%, before costs). [`scripts/forecast_live.py evaluate` → `results/forecast/labels_cv.json`]

Honest framing for interviews: the trading-lever tests failed (none of 8 passed after costs and the Deflated Sharpe bar), and the system is presented as calibrated research, not a profitable strategy.
