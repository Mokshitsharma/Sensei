"""Forward-test log for the price-target models.

Each trading day, after the close and before the next session opens, the
refit models (SENSEI_HOME/models/targets/h<h>/) predict every stock as of
the latest bar. One row per (horizon, ticker, date) is appended to an
append-only CSV: the published touch target (side, k, calibrated P, target
price; empty when nothing clears its threshold), the median price (B) and
the conformal range (C). Rows already in the log are never rewritten.

Scoring happens later, once h more bars exist: the log is joined to the
same labels as CV/test (src/targets/labels.add_labels) and scored with the
same A/B/C metrics and baselines (src/targets/metrics). A row only counts
if it was logged before the next session opened (`logged_before_outcome`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["h", "ticker", "date"]
COLS = KEY + ["logged_at", "model_id", "close", "sigma", "vix", "pub_side", "pub_k", "pub_p", "target_price",
              "q50", "lo", "hi", "median_price", "range_lo_price", "range_hi_price"]
NSE_OPEN_UTC = pd.Timedelta(hours=3, minutes=45)  # 09:15 IST
BAR_FINAL_UTC = pd.Timedelta(hours=10, minutes=30)  # 16:00 IST: 30 min after the 15:30 close


def bar_is_final(asof: pd.Timestamp, now_utc: pd.Timestamp) -> bool:
    """False while the session dated `asof` may still be running (its bar is partial)."""
    return pd.Timestamp(now_utc).tz_convert("UTC") >= (pd.Timestamp(asof).normalize() + BAR_FINAL_UTC).tz_localize("UTC")


def make_records(pred: pd.DataFrame, h: int, conformal: dict, model_id: str, logged_at: pd.Timestamp) -> pd.DataFrame:
    """pred: rows of one date after publish() (pub_side, pub_k, pub_p) with
    close, sigma and the quantile columns named in `conformal`."""
    out = pred[["ticker", "date", "close", "sigma", "pub_side", "pub_k", "pub_p", "q50"]].copy()
    out.insert(0, "h", h)
    out["logged_at"] = pd.Timestamp(logged_at).tz_convert("UTC") if pd.Timestamp(logged_at).tzinfo \
        else pd.Timestamp(logged_at).tz_localize("UTC")
    out["model_id"] = model_id
    out["vix"] = pred["vix"].to_numpy(float) if "vix" in pred else np.nan
    sign =np.where(out["pub_side"] == "up", 1.0, np.where(out["pub_side"] == "dn", -1.0, np.nan))
    out["target_price"] = out["close"] * np.exp(sign * out["pub_k"] * out["sigma"] * np.sqrt(h))
    out["lo"] = pred[conformal["lo"]].to_numpy() - conformal["e"]
    out["hi"] = pred[conformal["hi"]].to_numpy() + conformal["e"]
    out["median_price"] = out["close"] * np.exp(out["q50"])
    out["range_lo_price"] = out["close"] * np.exp(out["lo"])
    out["range_hi_price"] = out["close"] * np.exp(out["hi"])
    return out[COLS]


def read_log(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLS)
    log = pd.read_csv(path, parse_dates=["date"])
    log["logged_at"] = pd.to_datetime(log["logged_at"], utc=True)
    return log


def append_log(path: Path, rec: pd.DataFrame) -> int:
    """Append rows whose (h, ticker, date) is not logged yet. Returns rows added."""
    old = read_log(path)
    seen = set(map(tuple, old[KEY].astype({"h": int}).assign(date=lambda d: pd.to_datetime(d["date"])).to_numpy()))
    new = rec[[tuple(r) not in seen for r in rec[KEY].assign(date=pd.to_datetime(rec["date"])).to_numpy()]]
    if len(new):
        path.parent.mkdir(parents=True, exist_ok=True)
        new.assign(date=pd.to_datetime(new["date"]).dt.strftime("%Y-%m-%d"),
                   logged_at=new["logged_at"].map(lambda t: t.isoformat())) \
            .to_csv(path, mode="a", header=not path.exists(), index=False)
    return len(new)


def arm_rows(rec: pd.DataFrame, h: int, vix_min: float | None) -> pd.DataFrame:
    """Published rows of horizon h that belong to an arm. vix_min=None: every
    published row. Otherwise only rows whose signal-day India VIX >= vix_min
    (a missing VIX never qualifies)."""
    r = rec[(rec["h"] == h) & rec["pub_side"].isin(["up", "dn"])]
    if vix_min is not None:
        r = r[pd.to_numeric(r["vix"], errors="coerce") >= vix_min]
    return r


def resolved(log: pd.DataFrame, labels: pd.DataFrame, h: int) -> pd.DataFrame:
    """Logged rows of horizon h whose label has resolved, joined to labels
    (up_k, dn_k, touch0, fwd, end). Adds logged_before_outcome: logged before
    the session after `date` opened."""
    lg = log[log["h"] == h].drop(columns=["close", "sigma"])
    lab = labels[labels["fwd"].notna()].copy()
    nxt = lab.groupby("ticker")["date"].shift(-1)
    lab["next_open_utc"] = (nxt + NSE_OPEN_UTC).dt.tz_localize("UTC")
    m = lg.merge(lab, on=["ticker", "date"], how="inner")
    m["logged_before_outcome"] = m["logged_at"] < m["next_open_utc"]
    m["pub_side"] = m["pub_side"].where(m["pub_side"].isin(["up", "dn"]), None)
    return m.reset_index(drop=True)
