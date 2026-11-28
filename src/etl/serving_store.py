"""DuckDB serving store (data/serving.duckdb): the nightly job's outputs.

Tables
- signals(ticker, date, horizon, p_up, signal, p10, p50, p90, ..., model_version)
- levels(ticker, level_id, level, type, strength, first_seen, last_touched,
         active, broken_on, origin, last_touched_i)  + levels_meta (per-ticker step state)
- features_daily(ticker, date, <FEATURES>)

Levels are updated incrementally: only bars after levels_meta.last_date are
stepped through src/horizon/levels.py, using the stored active levels as the
starting state. Signals and features are upserted by (ticker, date[, horizon]).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from src.horizon import levels as lv
from src.utils import paths

if TYPE_CHECKING:
    import duckdb

DEFAULT_PATH = paths.data_dir() / "serving.duckdb"

SCHEMA = """
CREATE TABLE IF NOT EXISTS signals (
    ticker VARCHAR NOT NULL, date DATE NOT NULL, horizon INTEGER NOT NULL,
    p_up DOUBLE, signal VARCHAR, p10 DOUBLE, p50 DOUBLE, p90 DOUBLE,
    band50_low DOUBLE, band50_high DOUBLE, band80_low DOUBLE, band80_high DOUBLE,
    close DOUBLE, model_version VARCHAR NOT NULL, computed_at TIMESTAMP,
    PRIMARY KEY (ticker, date, horizon)
);
CREATE TABLE IF NOT EXISTS levels (
    ticker VARCHAR NOT NULL, level_id INTEGER NOT NULL, level DOUBLE, type VARCHAR,
    strength INTEGER, first_seen DATE, last_touched DATE, active BOOLEAN, broken_on DATE,
    origin VARCHAR, last_touched_i INTEGER,
    PRIMARY KEY (ticker, level_id)
);
CREATE TABLE IF NOT EXISTS levels_meta (
    ticker VARCHAR PRIMARY KEY, last_date DATE, n_bars INTEGER, prev_close DOUBLE, next_id INTEGER
);
"""


def connect(path: str | Path = DEFAULT_PATH) -> "duckdb.DuckDBPyConnection":
    import duckdb

    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(SCHEMA)
    return con


def _upsert(con, table: str, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    con.register("_b", df)
    try:
        cols = ", ".join(df.columns)
        con.execute(f"INSERT OR REPLACE INTO {table} ({cols}) SELECT {cols} FROM _b")  # nosec B608
    finally:
        con.unregister("_b")
    return len(df)


# ------------------------------------------------------------------ signals

def write_signals(con, rows: pd.DataFrame, model_version: str) -> int:
    df = pd.DataFrame({
        "ticker": rows["ticker"], "date": pd.to_datetime(rows["as_of"]).dt.date, "horizon": rows["horizon"],
        "p_up": rows["probability"], "signal": rows["signal"], "p10": rows["price_low"], "p50": rows["price_mid"],
        "p90": rows["price_high"], "band50_low": rows.get("band50_low"), "band50_high": rows.get("band50_high"),
        "band80_low": rows.get("band80_low"), "band80_high": rows.get("band80_high"), "close": rows["close"],
        "model_version": model_version, "computed_at": pd.Timestamp.now(tz="UTC").tz_localize(None),
    })
    return _upsert(con, "signals", df)


def latest_signals(con, ticker: str | None = None) -> pd.DataFrame:
    q = ("SELECT s.* FROM signals s JOIN (SELECT ticker, max(date) d FROM signals GROUP BY ticker) m "
         "ON s.ticker = m.ticker AND s.date = m.d")
    params = []
    if ticker:
        q += " WHERE s.ticker = ?"
        params.append(ticker)
    return con.execute(q + " ORDER BY s.ticker, s.horizon", params).df()


# ------------------------------------------------------------------ levels

def _state_to_frames(st: lv.LevelState) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = [{"ticker": st.ticker, "level_id": L.level_id, "level": L.level,
             "type": "support" if st.prev_close is not None and L.level < st.prev_close else "resistance",
             "strength": L.touches, "first_seen": pd.Timestamp(L.first_seen).date(),
             "last_touched": pd.Timestamp(L.last_touched).date(), "active": L.active,
             "broken_on": pd.Timestamp(L.broken_on).date() if L.broken_on is not None else None,
             "origin": L.origin, "last_touched_i": L.last_touched_i} for L in st.levels]
    meta = pd.DataFrame([{"ticker": st.ticker, "last_date": pd.Timestamp(st.last_date).date(),
                          "n_bars": st.n_bars, "prev_close": st.prev_close, "next_id": st.next_id}])
    return pd.DataFrame(rows), meta


def write_levels(con, st: lv.LevelState) -> None:
    levels, meta = _state_to_frames(st)
    con.execute("DELETE FROM levels WHERE ticker = ?", [st.ticker])
    _upsert(con, "levels", levels.astype({"broken_on": "object"}))
    _upsert(con, "levels_meta", meta)


def load_state(con, ticker: str) -> lv.LevelState | None:
    m = con.execute("SELECT * FROM levels_meta WHERE ticker = ?", [ticker]).df()
    if m.empty:
        return None
    m = m.iloc[0]
    st = lv.LevelState(ticker, next_id=int(m["next_id"]), n_bars=int(m["n_bars"]),
                       last_date=pd.Timestamp(m["last_date"]), prev_close=float(m["prev_close"]))
    rows = con.execute("SELECT * FROM levels WHERE ticker = ? ORDER BY level_id", [ticker]).df()
    for r in rows.itertuples():
        st.levels.append(lv.Level(int(r.level_id), float(r.level), r.origin, int(r.strength),
                                  pd.Timestamp(r.first_seen), pd.Timestamp(r.last_touched), int(r.last_touched_i),
                                  bool(r.active), None if pd.isna(r.broken_on) else pd.Timestamp(r.broken_on)))
    return st


def update_levels(con, bars: pd.DataFrame, ticker: str) -> int:
    """Step only the bars after the stored last_date. `bars` must include at
    least 2W bars before the first new one (for pivot confirmation).
    Returns the number of new bars processed."""
    g = bars[bars["ticker"] == ticker].sort_values("date").reset_index(drop=True) if "ticker" in bars else \
        bars.sort_values("date").reset_index(drop=True)
    st = load_state(con, ticker)
    if st is None:
        st, _ = lv.build(g, ticker)
        write_levels(con, st)
        return len(g)
    new = g.index[g["date"] > st.last_date]
    hi, lo, cl = (g[c].to_numpy(float) for c in ("high", "low", "close"))
    for k in new:
        a = max(0, k - 2 * lv.W)
        lv._step(st, pd.Timestamp(g.at[k, "date"]), cl[k], hi[a: k + 1], lo[a: k + 1])
    if len(new):
        write_levels(con, st)
    return len(new)


def levels_table(con, ticker: str | None = None) -> pd.DataFrame:
    if ticker:
        return con.execute("SELECT * FROM levels WHERE ticker = ? ORDER BY level", [ticker]).df()
    return con.execute("SELECT * FROM levels").df()


# ------------------------------------------------------------------ features

def write_features(con, panel: pd.DataFrame, feature_cols: list[str]) -> int:
    cols = ["ticker", "date", *feature_cols]
    df = panel[cols].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    exists = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'features_daily'").fetchone()[0]
    if not exists:
        def sqltype(c):
            k = df[c].dtype.kind
            return {"f": "DOUBLE", "i": "BIGINT", "u": "BIGINT", "b": "BOOLEAN"}.get(k, "DATE" if c == "date" else "VARCHAR")
        cols_sql = ", ".join(f'"{c}" {sqltype(c)}' for c in df.columns)
        con.execute(f"CREATE TABLE features_daily ({cols_sql}, PRIMARY KEY (ticker, date))")
    return _upsert(con, "features_daily", df)


def read_features(con, start: str | None = None, tickers: list[str] | None = None) -> pd.DataFrame:
    q, params = "SELECT * FROM features_daily WHERE 1=1", []
    if start:
        q += " AND date >= CAST(? AS DATE)"
        params.append(start)
    if tickers:
        q += " AND ticker IN (SELECT * FROM UNNEST(?))"
        params.append(list(tickers))
    df = con.execute(q + " ORDER BY ticker, date", params).df()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df
