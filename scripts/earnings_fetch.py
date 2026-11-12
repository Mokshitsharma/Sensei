"""Earnings (results) dates per stock from Yahoo -> SENSEI_HOME/data/earnings.parquet.

    python scripts/earnings_fetch.py

Point-in-time use (scripts/acc_run.py): SEBI LODR requires listed companies
to announce a results board meeting at least 2 working days ahead, so only
"results within the next 2 trading days" and "days since the last results"
are used as features; anything further ahead could be lookahead.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import yfinance as yf  # noqa: E402

from src.data.nifty50 import backtest_universe  # noqa: E402
from src.utils import paths  # noqa: E402


def main() -> int:
    rows = []
    for t in backtest_universe():
        try:
            e = yf.Ticker(t).get_earnings_dates(limit=100)
        except Exception as x:  # noqa: BLE001
            print(t, "ERR", x)
            continue
        if e is None or e.empty:
            print(t, "none")
            continue
        # Yahoo stamps in US time; convert to IST dates
        d = pd.DatetimeIndex(e.index).tz_convert("Asia/Kolkata").tz_localize(None).normalize()
        rows += [(t, x) for x in sorted(set(d))]
        print(t, len(set(d)), d.min().date(), d.max().date(), flush=True)
        time.sleep(1.0)
    out = pd.DataFrame(rows, columns=["ticker", "date"])
    out.to_parquet(paths.data_dir() / "earnings.parquet", index=False)
    print("wrote", len(out), "rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
