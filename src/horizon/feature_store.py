"""features_daily: the one feature table used by training, backtest and live.

- sync(con, bars): computes features (src/horizon/features.build_panel) from
  only the last TAIL bars per ticker and appends rows newer than what is
  stored. TAIL covers the longest window (504-day drawdown) and lets the
  EMAs converge (weight of the cut-off history < 1e-9), so incremental rows
  equal a full recompute (tested). Cross-sectional ranks are computed over
  every ticker in `bars`, so pass the whole universe.
- panel_from_store(con, horizons): features + forward labels built from the
  stored closes, for the backtest/training (`--from-store`).
- universe_ranks(): rank features for rows scored outside the universe run
  (e.g. one ticker in the legacy view) against that date's stored cross-section.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.etl import serving_store as ss
from src.horizon.features import CATEGORICAL, INDEX_FEATURES, STOCK_FEATURES, build_panel

TAIL = 1100
STORE_COLS = ["close", "filled", "sma_cross_up", *STOCK_FEATURES, *INDEX_FEATURES, *CATEGORICAL]
RANKED = {"rank_ret_21": "ret_21", "rank_ret_63": "ret_63", "rank_ret_252": "ret_252"}


def _last_dates(con) -> dict[str, pd.Timestamp]:
    try:
        rows = con.execute("SELECT ticker, max(date) FROM features_daily GROUP BY ticker").fetchall()
    except Exception:
        return {}
    return {t: pd.Timestamp(d) for t, d in rows}


def sync(con, bars: pd.DataFrame, tail: int = TAIL) -> int:
    """Append feature rows newer than the stored ones. Returns rows written."""
    last = _last_dates(con)
    recent = bars.sort_values(["ticker", "date"]).groupby("ticker", group_keys=False).tail(tail)
    panel = build_panel(recent, horizons=[])
    keep = panel[[d > last.get(t, pd.Timestamp.min) for t, d in zip(panel["ticker"], panel["date"])]]
    if keep.empty:
        return 0
    return ss.write_features(con, keep, STORE_COLS)


def panel_from_store(con, horizons: list[int], start: str | None = None) -> pd.DataFrame:
    df = ss.read_features(con, start=start).sort_values(["ticker", "date"]).reset_index(drop=True)
    g = df.groupby("ticker")
    lc = np.log(df["close"])
    for h in horizons:
        df[f"fwd_{h}"] = (g["close"].shift(-h).pipe(np.log) - lc).astype("float32")
        df[f"end_{h}"] = g["date"].shift(-h)
    return df


def universe_ranks(rows: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Replace rank_* in `rows` with the percentile of the row's value within
    `reference` (stored universe rows of the same date, or the latest date
    on or before it)."""
    rows = rows.copy()
    for i, r in rows.iterrows():
        ref = reference[reference["date"] <= r["date"]]
        if ref.empty:
            continue
        ref = ref[ref["date"] == ref["date"].max()]
        for rank_col, src in RANKED.items():
            vals = ref.loc[ref["ticker"] != r["ticker"], src].dropna().to_numpy()
            if len(vals) and pd.notna(r[src]):
                rows.at[i, rank_col] = (np.sum(vals < r[src]) + 1) / (len(vals) + 1)
    return rows


def training_panel(bars: pd.DataFrame, horizons: list[int], db_path) -> pd.DataFrame:
    """Sync the full history into features_daily, then read the panel back
    from it (float32 like build_panel). Training, backtest and live then all
    read the same stored feature rows."""
    con = ss.connect(db_path)
    try:
        sync(con, bars, tail=10 ** 7)
        panel = panel_from_store(con, horizons)
    finally:
        con.close()
    cols = [c for c in STOCK_FEATURES + INDEX_FEATURES if c in panel]
    panel[cols] = panel[cols].astype("float32")
    panel["sector"] = panel["sector"].astype(int)
    panel["filled"] = panel["filled"].astype(bool)
    return panel.reset_index(drop=True)
