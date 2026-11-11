"""Forward logger: append-only, logged before the outcome, scored on the same labels."""

import numpy as np
import pandas as pd

from src.targets.forward import append_log, bar_is_final, make_records, read_log, resolved
from src.targets.labels import add_labels

CONF = {"lo": "q10", "hi": "q90", "e": 0.01}


def _bars(n=30):
    d = pd.bdate_range("2026-01-01", periods=n)
    rng = np.random.default_rng(0)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({"ticker": "AAA", "date": d, "close": c, "high": c * 1.01, "low": c * 0.99,
                         "vol_21": 0.01})


def _pred(day, side="up", k=1.0):
    return pd.DataFrame({"ticker": ["AAA"], "date": [day], "close": [100.0], "sigma": [0.01], "pub_side": [side],
                         "pub_k": [k], "pub_p": [0.85], "q50": [0.002], "q10": [-0.02], "q90": [0.02]})


def test_make_records_prices():
    r = make_records(_pred(pd.Timestamp("2026-01-05")), 5, CONF, "m1", pd.Timestamp("2026-01-05 12:00", tz="UTC"))
    assert np.isclose(r["target_price"].iloc[0], 100 * np.exp(1.0 * 0.01 * np.sqrt(5)))
    assert np.isclose(r["range_lo_price"].iloc[0], 100 * np.exp(-0.03))
    assert np.isclose(r["median_price"].iloc[0], 100 * np.exp(0.002))
    dn = make_records(_pred(pd.Timestamp("2026-01-05"), "dn"), 5, CONF, "m1", pd.Timestamp("2026-01-05", tz="UTC"))
    assert dn["target_price"].iloc[0] < 100
    none = make_records(_pred(pd.Timestamp("2026-01-05"), None, np.nan), 5, CONF, "m1",
                        pd.Timestamp("2026-01-05", tz="UTC"))
    assert np.isnan(none["target_price"].iloc[0])


def test_append_only_never_rewrites(tmp_path):
    p = tmp_path / "log.csv"
    day = pd.Timestamp("2026-01-05")
    first = make_records(_pred(day), 5, CONF, "m1", pd.Timestamp("2026-01-05 12:00", tz="UTC"))
    assert append_log(p, first) == 1
    again = make_records(_pred(day, "dn"), 5, CONF, "m2", pd.Timestamp("2026-01-06 12:00", tz="UTC"))
    assert append_log(p, again) == 0  # same (h, ticker, date): kept as first logged
    other_h = make_records(_pred(day), 1, CONF, "m1", pd.Timestamp("2026-01-05 12:00", tz="UTC"))
    assert append_log(p, other_h) == 1
    log = read_log(p)
    assert len(log) == 2 and log.loc[log["h"] == 5, "pub_side"].iloc[0] == "up"
    assert log.loc[log["h"] == 5, "model_id"].iloc[0] == "m1"


def test_resolved_matches_labels_and_flags_late_rows(tmp_path):
    bars = _bars()
    lab = add_labels(bars, 5)
    p = tmp_path / "log.csv"
    d0, d1 = bars["date"].iloc[3], bars["date"].iloc[4]
    on_time = make_records(_pred(d0), 5, CONF, "m", d0 + pd.Timedelta(hours=12))
    on_time["close"] = bars["close"].iloc[3]
    late = make_records(_pred(d1), 5, CONF, "m", bars["date"].iloc[6].tz_localize("UTC"))  # after next open
    append_log(p, on_time)
    append_log(p, late)
    last = make_records(_pred(bars["date"].iloc[-1]), 5, CONF, "m", bars["date"].iloc[-1].tz_localize("UTC"))
    append_log(p, last)  # label not resolved yet
    r = resolved(read_log(p), lab, 5)
    assert list(r["date"]) == [d0, d1]
    assert list(r["logged_before_outcome"]) == [True, False]
    assert r["up_1.0"].iloc[0] == lab.loc[3, "up_1.0"]


def test_partial_bar_is_not_final():
    day = pd.Timestamp("2026-11-11")
    assert not bar_is_final(day, pd.Timestamp("2026-11-11 12:40", tz="Asia/Kolkata"))
    assert not bar_is_final(day, pd.Timestamp("2026-11-11 15:45", tz="Asia/Kolkata"))
    assert bar_is_final(day, pd.Timestamp("2026-11-11 16:05", tz="Asia/Kolkata"))
    assert bar_is_final(pd.Timestamp("2026-11-09"), pd.Timestamp("2026-11-11 12:40", tz="Asia/Kolkata"))


def test_weekly_summary_scores_resolved_rows(tmp_path):
    from scripts.targets_weekly import summarize

    bars = _bars(80)
    p = tmp_path / "log.csv"
    for i in range(20, 70):
        d = bars["date"].iloc[i]
        rec = make_records(_pred(d, "up", 0.5), 1, CONF, "m", d.tz_localize("UTC") + pd.Timedelta(hours=11))
        rec["close"] = bars["close"].iloc[i]
        append_log(p, rec)
    text = summarize(read_log(p), bars, 7, bars["date"].iloc[-1])
    line = next(x for x in text.splitlines() if x.startswith("| h1 all resolved"))
    assert "| 50 |" in line  # every logged row resolved and logged before the next open
    assert "last 7 days" in text
