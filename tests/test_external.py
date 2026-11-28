"""External collectors (SYNTHETIC headlines and prices, labelled as such; no network)."""

import numpy as np
import pandas as pd
import pytest

from src.external import benchmark, collect, parse, store


@pytest.mark.parametrize("title,ticker,action,target", [
    ("Buy TCS; target Rs 4,200: Motilal Oswal", "TCS.NS", "buy", 4200.0),
    ("Sell Hero Moto, target price ₹3,950 says Nomura", "HEROMOTOCO.NS", "sell", 3950.0),
    ("Accumulate State Bank of India with a target of Rs 980: ICICI Securities", "SBIN.NS", "buy", 980.0),
    ("Jefferies retains hold on Bajaj Finserv", "BAJAJFINSV.NS", "hold", None),
])
def test_regex_extract(title, ticker, action, target, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    call, src = parse.extract(title)
    assert call is not None and src == "regex"
    assert (call.ticker, call.action, call.target) == (ticker, action, target)


def test_no_call_for_market_news_or_two_stocks(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert parse.extract("BSE Sensex rises 300 points as banks gain")[0] is None
    assert parse.extract("Buy Infosys and TCS: brokerages")[0] is None  # ambiguous
    assert parse.extract("Reliance shares rise 2%")[0] is None  # no action word


def test_rss_parse_and_pit(tmp_path):
    xml = """<rss><channel><item><title>Buy ITC; target Rs 520: Sharekhan</title><link>https://x/1</link>
    <pubDate>Mon, 30 Nov 2026 04:00:00 GMT</pubDate></item>
    <item><title>Buy Titan; target Rs 4000: Emkay</title><link>https://x/2</link>
    <pubDate>Mon, 02 Nov 2026 04:00:00 GMT</pubDate></item></channel></rss>"""
    items = collect.parse_rss(xml)
    assert len(items) == 2 and items[0]["published"] == pd.Timestamp("2026-11-30 04:00")
    con = store.connect(tmp_path / "e.duckdb")
    now = pd.Timestamp("2026-11-30 12:00")
    df = pd.DataFrame([{"id": store.hid(i["link"], i["title"]), "source": "t", "title": i["title"], "link": i["link"],
                        "published": i["published"], "collected_at": now} for i in items])
    assert store.insert_new(con, "headlines", df, ["id"]) == 2
    assert store.insert_new(con, "headlines", df, ["id"]) == 0  # first collection wins
    assert collect.extract_calls(con) == 2
    pit = dict(con.execute("SELECT ticker, pit_ok FROM broker_calls").fetchall())
    assert pit == {"ITC.NS": True, "TITAN.NS": False}  # the 4-week-old item is not a live call


def test_benchmark_signed_excess():
    days = pd.bdate_range("2026-11-02", periods=10)  # SYNTHETIC: A rises 1%/day, B flat
    bars = pd.concat([pd.DataFrame({"ticker": "A.NS", "date": days, "open": 100 * 1.01 ** np.arange(10),
                                    "close": 100 * 1.01 ** np.arange(10)}),
                      pd.DataFrame({"ticker": "B.NS", "date": days, "open": 100.0, "close": 100.0})])
    calls = pd.DataFrame({"ticker": ["A.NS", "A.NS"], "date": [days[0], days[0]], "direction": [1, -1],
                          "group": ["long", "short"]})
    s = benchmark.score(calls, bars)
    assert s.loc[0, "ex_5"] > 0 and s.loc[1, "ex_5"] < 0 and not s.loc[0, "matured_21"]
