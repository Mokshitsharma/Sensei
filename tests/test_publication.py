"""Publish times, void late calls, NSE holidays and the like-for-like paper benchmark (SYNTHETIC data)."""

import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from src.forecast import calls, publication as P

# Real NSE calendar around Guru Nanak Jayanti: Tuesday 24 Nov 2026 was a holiday.
CAL = pd.DatetimeIndex(["2026-11-20", "2026-11-23", "2026-11-25", "2026-11-26", "2026-11-27", "2026-11-30"])


def ist(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="Asia/Kolkata")


@pytest.mark.parametrize("day,at,want", [
    ("2026-11-26", "2026-11-26 19:00", "on_time"),
    ("2026-11-26", "2026-11-27 09:14:59", "on_time"),
    ("2026-11-26", "2026-11-27 09:15", "late"),
    ("2026-11-27", "2026-11-29 00:17", "on_time"),   # weekend: the first session is Monday
    ("2026-11-23", "2026-11-24 14:00", "on_time"),   # holiday: the first session is Wednesday the 25th
    ("2026-11-23", "2026-11-25 09:30", "late"),
    ("2026-11-30", "2026-11-30 22:00", "on_time"),   # next session unknown, but no holiday can change this
    ("2026-11-30", "2026-12-01 10:00", "pending"),   # late unless 1 Dec turns out to be a holiday
    ("2026-11-26", None, "unverified"),
])
def test_status(day, at, want):
    assert P.status(day, at and ist(at), CAL)[0] == want
    if at:  # the DuckDB column is naive UTC
        assert P.status(day, ist(at).tz_convert("UTC").tz_localize(None), CAL)[0] == want


def test_sessions_keep_a_day_the_index_lacks():
    b = pd.DataFrame([(t, d) for t in ("^NSEI", "A.NS", "B.NS", "C.NS") for d in CAL
                      if not (t == "^NSEI" and d == CAL[3])] + [("A.NS", pd.Timestamp("2026-11-28"))],
                     columns=["ticker", "date"])
    got = P.sessions(b)
    assert CAL[3] in got and pd.Timestamp("2026-11-28") not in got  # one stray bar is not a session


def _call(day, ticker="A.NS", label="Strong Bullish", **kw):
    return {"signal_date": pd.Timestamp(day).date(), "ticker": ticker, "h": 1, "label": label, "strength": 5, "S": 0.9,
            "close": 100.0, "target": 104.0, "stop": 97.0, "down_level": 96.0, "p_up": 0.4, "p_dn": 0.3, "p_tb": 0.38,
            "reward_risk": 1.33, "ladder": "[]", "reasons": "[]", "track": "{}", "model_id": "x",
            "logged_at": pd.Timestamp(day) + pd.Timedelta(hours=11), **kw}


@pytest.fixture
def con(tmp_path):
    """Two scored dates: 26 Nov public in time (stopped out), 27 Nov public after Monday's open (hit its target)."""
    c = calls.connect(tmp_path / "t.duckdb")
    calls.save_calls(c, pd.DataFrame([_call("2026-11-26")]))
    calls.save_calls(c, pd.DataFrame([_call("2026-11-27")]))
    c.execute("INSERT INTO publications VALUES ('2026-11-26', '2026-11-26 13:00', 'push', 'run'),"
              " ('2026-11-27', '2026-11-30 05:00', 'commit', 'sha')")
    bars = pd.DataFrame({"ticker": "A.NS", "date": CAL, "open": 100.0, "high": [101.0] * 5 + [105.0],
                         "low": [99.0] * 4 + [96.0, 99.0], "close": 100.0})
    assert calls.score_matured(c, bars, now=pd.Timestamp("2026-12-01", tz="UTC")) == 2
    yield c
    c.close()


def test_late_calls_are_shown_but_not_in_the_headline(con):
    from src.delivery import publish

    sc = publish.scorecard(con, P.table(con, CAL))
    assert (sc["scored"], sc["on_time_dates"], sc["scored_dates"]) == (1, 1, 2)
    assert [r["n"] for r in sc["by_label"]] == [1] and sc["by_label"][0]["stop_first"] == 1.0
    assert sum(b["n"] for b in sc["calibration_p_up"]) == 1 and sc["by_stock"][0]["n"] == 1
    assert sc["excluded"]["scored"] == 1 and sc["excluded"]["by_label"][0]["target_first"] == 1.0
    assert [r["status"] for r in sc["dates"]] == ["on_time", "late"]
    assert sc["dates"][1]["published_at"] == "2026-11-30T10:30:00+05:30"
    assert con.execute("SELECT count(*) FROM calls").fetchone()[0] == 2  # nothing removed
    al = publish.alerts(con, "2026-11-30", P.table(con, CAL))
    assert "void: published after the open" in publish.alerts_text(al, "2026-11-30")


def test_a_call_without_a_publish_time_never_counts(con):
    from src.delivery import publish

    con.execute("DELETE FROM publications")
    sc = publish.scorecard(con, P.table(con, CAL))
    assert sc["scored"] == 0 and sc["excluded"]["scored"] == 2


def test_benchmark_separates_void_calls(con):
    from src.external import benchmark, store

    ext = store.connect(":memory:")
    bars = pd.concat([pd.DataFrame({"ticker": t, "date": CAL, "open": 100.0, "close": 100.0}) for t in ("^NSEI", "A.NS")])
    got = {r["group"]: r["calls"] for r in benchmark.build(ext, con, bars, pd.Timestamp("2026-12-01"))["rows"]}
    assert got == {"Sensei: bullish": 1, "Sensei: bullish (not on time, void)": 1}


def _git(d, *a, when="2026-11-26T13:00:00+00:00"):
    import os

    env = {**os.environ, "GIT_COMMITTER_DATE": when, "GIT_AUTHOR_DATE": when}
    subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a],
                   check=True, capture_output=True, env=env)


def test_publish_times_from_git_then_from_the_push(tmp_path, monkeypatch):
    import scripts.publication as S
    from src.delivery import publish

    monkeypatch.setenv("SENSEI_STATE", str(tmp_path))
    monkeypatch.setenv("GITHUB_RUN_ID", "7")
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setattr(S, "server_time", lambda: (pd.Timestamp("2026-11-30 05:00", tz="UTC"), "push"))
    state = publish.state_dir()
    head = "signal_date,ticker,ladder\n"
    a, b = '2026-11-26,A.NS,"[1, 2]"\n', '2026-11-27,A.NS,"[1, 2]"\n'
    _git(state, "init", "-q")
    (state / "calls.csv").write_text(head + a)
    _git(state, "add", "-A")
    _git(state, "commit", "-qm", "1")
    (state / "calls.csv").write_text(head + a + b)
    _git(state, "add", "-A")
    _git(state, "commit", "-qm", "2", when="2026-11-30T04:59:00+00:00")
    # the older date takes its commit time, the date in the commit just pushed takes the server time after the push
    publish.write_site("publications", {"rule": "", "rows": [
        {"signal_date": "2026-11-27", "published_at": None, "first_session_open": None, "status": "unverified"}]})
    assert S.cmd_pushed(state) == 0
    got = pd.read_csv(state / "publications.csv", dtype=str).set_index("signal_date")
    assert got.loc["2026-11-27", "published_at"] == "2026-11-30 05:00:00"
    assert got.loc["2026-11-27", "evidence"] == "https://github.com/o/r/actions/runs/7"
    assert "2026-11-26" not in got.index
    assert json.loads((state / "site" / "publications.json").read_text())["rows"][0]["status"] == "pending"
    assert S.cmd_backfill(state) == 0
    got = pd.read_csv(state / "publications.csv", dtype=str).set_index("signal_date")
    assert got.loc["2026-11-26", ["published_at", "source"]].tolist() == ["2026-11-26 13:00:00", "commit"]
    before = (state / "publications.csv").read_bytes()
    S.cmd_backfill(state), S.cmd_pushed(state)
    assert (state / "publications.csv").read_bytes() == before  # a recorded time is never changed


def test_no_git_history_means_unverified(tmp_path, monkeypatch):
    import scripts.publication as S

    (tmp_path / "calls.csv").write_text("signal_date,ticker\n2026-11-26,A.NS\n")
    S.cmd_backfill(tmp_path)
    assert S._missing(tmp_path) == ["2026-11-26"]


def test_state_round_trip_keeps_publish_times(con, tmp_path, monkeypatch):
    from src.delivery import publish
    from src.external import store

    monkeypatch.setenv("SENSEI_STATE", str(tmp_path / "state"))
    publish.dump_state(con, store.connect(":memory:"))
    fresh = calls.connect(tmp_path / "fresh.duckdb")
    publish.load_state(fresh, store.connect(":memory:"))
    pd.testing.assert_frame_equal(P.table(fresh, CAL), P.table(con, CAL))
    fresh.close()


def test_later_attempts_stop_once_today_is_out(tmp_path, monkeypatch):
    import scripts.evening as E
    from src.delivery import publish

    monkeypatch.setenv("SENSEI_STATE", str(tmp_path))
    day = pd.Timestamp("2026-12-22").date()
    assert not E.published_today(day)
    publish.write_site("calls_latest", {"asof": "2026-12-22"})
    publish.write_site("status", {"ok": True, "finished": "2026-12-22 19:05:00+05:30"})
    assert E.published_today(day) and not E.published_today(pd.Timestamp("2026-12-23").date())
    publish.write_site("status", {"ok": False, "finished": "2026-12-22 19:05:00+05:30"})
    assert not E.published_today(day)  # a failed run is retried


def test_partial_universe_waits_only_while_the_evening_lasts():
    from scripts.forecast_live import wait_for_bars
    from src.data.nifty50 import backtest_universe

    u, day = backtest_universe(), pd.Timestamp("2026-12-22")
    assert wait_for_bars(u, day, ist("2026-12-22 16:53")) == []
    assert wait_for_bars(u[1:], day, ist("2026-12-22 16:53")) == [u[0]]
    assert wait_for_bars(u[1:], day, ist("2026-12-22 20:47")) == []
    assert wait_for_bars(u[1:], day, ist("2026-12-23 08:00")) == []


# ------------------------------------------------------------------ paper portfolio

def _paper(bars, nifty):
    from src.forecast.paper import run

    c = pd.DataFrame({"signal_date": [CAL[0]], "ticker": ["A.NS"], "label": ["Strong Bullish"], "S": [0.9],
                      "target": [200.0], "stop": [10.0], "h": [5]})
    return run(c, bars, nifty)


def test_nifty_starts_at_the_same_open_as_the_portfolio():
    o, c = np.array([100, 100, 110, 110, 110, 110.0]), np.array([100, 110, 110, 110, 110, 110.0])
    bars = pd.DataFrame({"ticker": "A.NS", "date": CAL, "open": o, "high": c + 1, "low": o - 1, "close": c})
    res = _paper(bars, pd.DataFrame({"open": o, "close": c}, index=CAL))
    # stock and index make the same +10% on the first day; the index must show it too
    assert res["equity"][0]["nifty"] == pytest.approx(1_100_000)
    assert res["stats"]["nifty_return"] == pytest.approx(0.10)


def test_a_missing_bar_does_not_drop_the_position_from_the_equity():
    bars = pd.concat([pd.DataFrame({"ticker": t, "date": CAL, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0})
                      for t in ("A.NS", "B.NS")])
    bars = bars[~((bars["ticker"] == "A.NS") & (bars["date"] == CAL[3]))]
    res = _paper(bars, pd.DataFrame({"open": 100.0, "close": 100.0}, index=CAL))
    assert res["stats"]["max_drawdown"] > -0.01


def test_the_index_is_not_a_stock_in_the_benchmark_universe(tmp_path):
    from src.external import benchmark, store

    ext = store.connect(":memory:")
    ext.execute("""INSERT INTO broker_calls (headline_id, ticker, action, published, pit_ok)
                   VALUES ('1', 'A.NS', 'buy', '2026-11-20 05:00', true)""")
    bars = pd.concat([pd.DataFrame({"ticker": "^NSEI", "date": CAL, "open": 100.0, "close": 150.0}),
                      pd.DataFrame({"ticker": "A.NS", "date": CAL, "open": 100.0, "close": 100.0})])
    empty = calls.connect(tmp_path / "e.duckdb")
    r = benchmark.build(ext, empty, bars, pd.Timestamp("2026-12-01"))["rows"][0]
    empty.close()
    assert r["group"] == "Analysts: buy" and r["mean_excess_5"] == pytest.approx(0.0)
