"""Tool Verifier: validation messages, scoring rules, P&L parity, in-memory API."""

import numpy as np
import pandas as pd
import pytest

from src.targets import verify as V


def _bars(ticker="AAA.NS", n=700, seed=1):
    d = pd.bdate_range("2023-01-02", periods=n)
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
    o = c * np.exp(rng.normal(0, 0.004, n))
    hi = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.006, n)))
    lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.006, n)))
    return pd.DataFrame({"ticker": ticker, "date": d, "open": o, "high": hi, "low": lo, "close": c})


def _csv(lines):
    return ("date,ticker,direction,target_price,horizon_days\n" + "\n".join(lines)).encode()


def test_parse_reports_row_and_column_errors():
    p = V.parse_csv(_csv(["2024-13-01,AAA.NS,up,10,1", "2024-01-02,AAA,sideways,10,1", "2024-01-03,AAA.NS,up,-4,40",
                          "2024-01-04,AAA,down,99.5,"]))
    cols = {(e["row"], e["column"]) for e in p.errors}
    assert (1, "date") in cols and (2, "direction") in cols
    assert (3, "target_price") in cols and (3, "horizon_days") in cols
    assert len(p.rows) == 1 and p.rows.iloc[0]["ticker"] == "AAA.NS" and p.rows.iloc[0]["h"] == 1


def test_parse_file_level_errors():
    assert V.parse_csv(b"date,ticker\n2024-01-01,AAA.NS\n").errors[0]["column"] in ("direction", "target_price")
    assert "no rows" in V.parse_csv(b"date,ticker,direction,target_price\n").errors[0]["message"]
    assert "larger" in V.parse_csv(b"x" * (V.MAX_BYTES + 1)).errors[0]["message"]


def test_hit_matches_label_rule_and_baseline_is_point_in_time():
    b = _bars()
    i = 600
    c0 = b["close"].iloc[i]
    up = c0 * 1.004
    rows = V.parse_csv(_csv([f"{b['date'].iloc[i].date()},AAA.NS,up,{up},3"])).rows
    res = V.score(rows, b)
    r = res["rows"][0]
    assert r["status"] == "scored"
    assert r["hit"] == bool(b["high"].iloc[i + 1: i + 4].max() >= up)
    # baseline uses only windows that ended by the signal day: changing later bars must not move it
    b2 = b.copy()
    b2.loc[i + 1:, ["high", "low", "close", "open"]] *= 1.5
    assert V.score(rows, b2)["rows"][0]["baseline"] == pytest.approx(r["baseline"])
    # manual baseline
    dist = np.log(up / c0)
    js = np.arange(i - V.BASELINE_DAYS - 3, i - 3 + 1)
    js = js[js >= 0]
    man = np.mean([np.log(b["high"].iloc[j + 1: j + 4].max() / b["close"].iloc[j]) >= dist for j in js])
    assert r["baseline"] == pytest.approx(man)


def test_unresolved_wrong_side_and_missing_data():
    b = _bars()
    last = b["date"].iloc[-1].date()
    rows = V.parse_csv(_csv([f"{last},AAA.NS,up,1000,1", f"{b['date'].iloc[650].date()},AAA.NS,up,1,1",
                             f"{b['date'].iloc[650].date()},BBB.NS,up,1000,1", "2023-01-01,AAA.NS,up,1000,1"])).rows
    st = [r["status"] for r in V.score(rows, b)["rows"]]
    assert st == ["unresolved", "invalid", "no_data", "no_data"]


def test_pnl_matches_targets_validate_simulate():
    tv = pytest.importorskip("scripts.targets_validate")
    b = _bars().reset_index(drop=True)
    b["bi"] = np.arange(len(b))
    rng = np.random.default_rng(3)
    idx = rng.choice(np.arange(560, 680), 40, replace=False)
    sides = rng.choice(["up", "dn"], 40)
    h = 5
    tgts = [b["close"].iloc[i] * np.exp((1 if s == "up" else -1) * rng.uniform(0.002, 0.03)) for i, s in zip(idx, sides)]
    lines = [f"{b['date'].iloc[i].date()},AAA.NS,{'up' if s == 'up' else 'down'},{t!r},{h}"
             for i, s, t in zip(idx, sides, tgts)]
    res = V.score(V.parse_csv(_csv(lines)).rows, b)
    tr = pd.DataFrame({"ticker": "AAA.NS", "date": b["date"].iloc[idx].to_numpy(), "bi": idx, "pub_side": sides})
    dist = np.abs(np.log(np.array(tgts) / b["close"].iloc[idx].to_numpy()))
    tr["sigma"] = dist / np.sqrt(h)  # k * sigma * sqrt(h) == dist with k = 1
    sim = tv.simulate(tr, b, h, 1.0, V.COST_PER_SIDE, None, "close")
    ours = np.array([r["net"] for r in res["rows"]])
    assert np.allclose(np.sort(ours), np.sort(sim["net"].to_numpy()), atol=1e-12)


def test_summary_and_verdict_are_built_from_numbers():
    b = _bars()
    lines = [f"{b['date'].iloc[i].date()},AAA.NS,up,{b['close'].iloc[i] * 1.003},1" for i in range(571, 700)]
    out = V.run(_csv(lines), lambda t, s, e: b)
    s = out["summary"]
    assert out["ok"] and s["n_scored"] == len(lines) - 1  # the last bar cannot resolve
    assert s["coverage"] == pytest.approx(s["n_scored"] / len(lines))
    assert f"{s['hit_rate']:.0%}" in out["verdict"] and f"{s['baseline']:.0%}" in out["verdict"]
    assert V.verdict({"n_scored": 0}).startswith("No prediction")


def test_api_scores_in_memory_and_writes_nothing(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from api.lean import app
    from api.routes import verify as R

    b = _bars()
    monkeypatch.setattr(R, "fetch_prices", lambda t, s, e: b)
    monkeypatch.chdir(tmp_path)
    c = TestClient(app)
    lines = [f"{b['date'].iloc[i].date()},AAA.NS,up,{b['close'].iloc[i] * 1.003},1" for i in range(600, 640)]
    r = c.post("/api/verify", content=_csv(lines), headers={"Content-Type": "text/csv"})
    assert r.status_code == 200
    j = r.json()
    assert j["ok"] and j["summary"]["n_scored"] == 40 and isinstance(j["verdict"], str)
    assert list(tmp_path.iterdir()) == []
    assert c.post("/api/verify", content=b"", headers={"Content-Type": "text/csv"}).status_code == 400
    big = b"x" * (V.MAX_BYTES + 10)
    assert c.post("/api/verify", content=big, headers={"Content-Type": "text/csv"}).status_code == 413
    assert c.get("/api/verify/format").json()["required"] == V.REQUIRED


def _store(tmp_path, b):
    for y, g in b.groupby(b["date"].dt.year):
        g.to_parquet(tmp_path / f"{y}.parquet", index=False)


def test_store_first_yahoo_only_for_gaps(tmp_path, monkeypatch):
    from api.routes import verify as R

    b = _bars()
    _store(tmp_path, b)
    monkeypatch.setattr(R, "STORE", tmp_path)
    calls = []

    z = _bars("ZZZ.NS", n=50).assign(date=lambda x: x["date"].astype("datetime64[ns]"))

    def fake_yahoo(t, s, e):
        calls.append((tuple(t), s, e))
        return z if t == ["ZZZ.NS"] else pd.DataFrame(columns=R.COLS)

    monkeypatch.setattr(R, "yahoo", fake_yahoo)
    last = b["date"].max()
    after_close = pd.Timestamp(last.date(), tz="Asia/Kolkata") + pd.Timedelta(hours=17)
    s0, e0 = str(b["date"].iloc[100].date()), str(b["date"].iloc[400].date())

    out = R.fetch_prices(["AAA.NS"], s0, e0, now=after_close)  # span inside the store
    assert calls == [] and len(out) == 301 and out["close"].tolist() == b["close"].iloc[100:401].tolist()

    later = after_close + pd.Timedelta(days=7)  # store is a week stale: top up only after its last date
    mixed = R.fetch_prices(["AAA.NS", "ZZZ.NS"], s0, str((last + pd.Timedelta(days=30)).date()), now=later)
    assert (mixed["ticker"] == "ZZZ.NS").sum() == 50  # store ([us]) and Yahoo ([ns]) frames combine
    assert calls[0][0] == ("ZZZ.NS",) and calls[0][1] == s0  # unknown ticker: whole range
    assert calls[1][0] == ("AAA.NS",) and calls[1][1] == str((last + pd.Timedelta(days=1)).date())

    calls.clear()  # the store already holds the latest final bar: nothing missing
    R.fetch_prices(["AAA.NS"], s0, str((last + pd.Timedelta(days=30)).date()), now=after_close)
    assert calls == []


def test_app_data_routes(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from api.lean import app
    from api.routes import webdata as W

    (tmp_path / "stocks").mkdir()
    (tmp_path / "market.json").write_text('{"as_of":"2026-11-11"}')
    (tmp_path / "stocks" / "tcs.json").write_text('{"symbol":"TCS"}')
    monkeypatch.setattr(W, "DATA", tmp_path)
    c = TestClient(app)
    assert c.get("/api/v2/market").json() == {"as_of": "2026-11-11"}
    assert c.get("/api/v2/stocks/tcs").json() == {"symbol": "TCS"}
    assert c.get("/api/v2/track").status_code == 404  # not exported
    assert c.get("/api/v2/secrets").status_code == 404  # not a dataset
    assert c.get("/api/v2/stocks/..%2Fmarket").status_code == 404
