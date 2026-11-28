"""NOT IN THE ACTIVE PIPELINE (2026-11-28): Google News RSS (`news.google.com/rss/...`) is disallowed for all
user agents by its robots.txt, so this script is not scheduled anywhere and its output is not a default
input (brain/SOURCES.md). Kept for reference only; do not run it against Google News.

Historical headlines per stock from Google News RSS (month windows, 2016 on),
scored with FinBERT -> SENSEI_HOME/data/news.parquet (ticker, date, tone, articles).

    python scripts/news_rss.py fetch     # resumable; one request per ~2 s
    python scripts/news_rss.py recent    # daily: the current and previous month again
    python scripts/news_rss.py score     # FinBERT (ProsusAI/finbert) on new headlines; heavy, run alone
    python scripts/news_rss.py build     # daily features: tone = mean(P(pos) - P(neg)), articles = count

Google returns at most ~100 items per query and indexes old months thinly
(about 10-20 headlines per stock-month before 2020), so the features are
sparse in early years. Items dated outside the query window are dropped.
Point in time: the v2 pipeline uses news dated strictly before the signal
date (scripts/acc_run.with_ext).
"""

from __future__ import annotations

import os
import sys
import time
from email.utils import parsedate_to_datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import feedparser  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

from src.data.nifty50 import FORMER_CONSTITUENTS, NIFTY_50  # noqa: E402
from src.utils import paths  # noqa: E402

URL = "https://news.google.com/rss/search"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
START = pd.Timestamp("2016-01-01")
DELAY = 2.0


def raw_dir() -> Path:
    d = paths.home() / "raw" / "news_rss"
    d.mkdir(parents=True, exist_ok=True)
    return d


def months(until: pd.Timestamp) -> list[pd.Timestamp]:
    return list(pd.date_range(START, until, freq="MS"))


def query(name: str, m0: pd.Timestamp) -> pd.DataFrame:
    m1 = m0 + pd.offsets.MonthBegin(1)
    q = f'"{name}" after:{m0:%Y-%m-%d} before:{m1:%Y-%m-%d}'
    for attempt in range(5):
        try:
            r = requests.get(URL, params={"q": q, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}, headers=UA, timeout=40)
        except requests.RequestException:
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 200:
            break
        time.sleep(30 * (attempt + 1))  # 429 / 503: back off
    else:
        raise RuntimeError(f"failed: {q}")
    rows = []
    for e in feedparser.parse(r.content).entries:
        try:
            ts = parsedate_to_datetime(e.get("published", "")).astimezone(None).replace(tzinfo=None)
        except (TypeError, ValueError):
            continue
        if m0 <= ts < m1:
            rows.append({"published": ts, "title": e.get("title", ""), "source": (e.get("source") or {}).get("title", "")})
    return pd.DataFrame(rows, columns=["published", "title", "source"])


def fetch(recent_only: bool = False) -> None:
    now = pd.Timestamp.now().normalize()
    for name, ticker in {**NIFTY_50, **FORMER_CONSTITUENTS}.items():
        ms = months(now)
        if recent_only:
            ms = ms[-2:]
        for m0 in ms:
            f = raw_dir() / f"{ticker}_{m0:%Y%m}.parquet"
            current = m0 >= now - pd.offsets.MonthBegin(1)
            if f.exists() and not current:
                continue
            query(name, m0).assign(ticker=ticker).to_parquet(f, index=False)
            time.sleep(DELAY)
        print(ticker, "ok", flush=True)


# Extra names a headline may use for a stock (matched case-insensitively, whole words).
ALIASES = {"ETERNAL.NS": ["Zomato", "Eternal"], "TMPV.NS": ["Tata Motors"], "LTM.NS": ["LTIMindtree", "LTI Mindtree"],
           "LT.NS": ["Larsen", "L&T"], "HINDUNILVR.NS": ["HUL", "Hindustan Unilever"], "SBIN.NS": ["SBI", "State Bank"],
           "RELIANCE.NS": ["Reliance Industries", "RIL"], "M&M.NS": ["Mahindra & Mahindra", "M&M"],
           "BHARTIARTL.NS": ["Airtel"], "INDIGO.NS": ["IndiGo", "InterGlobe"], "BAJAJ-AUTO.NS": ["Bajaj Auto"]}


def ingest_hf() -> None:
    """LogeshChandran/money_control_news (Moneycontrol, 2024-09..2025-01), already downloaded to
    SENSEI_HOME/raw/hf_mc/mc.parquet; headlines matched to stocks by name -> raw/news_rss/hfmc_<ticker>.parquet."""
    import re

    src = paths.home() / "raw" / "hf_mc" / "mc.parquet"
    d = pd.read_parquet(src, columns=["title", "article datetime", "article date"])
    d["published"] = pd.to_datetime(d["article datetime"], errors="coerce").fillna(
        pd.to_datetime(d["article date"], errors="coerce"))
    d = d.dropna(subset=["published", "title"])
    for name, ticker in {**NIFTY_50, **FORMER_CONSTITUENTS}.items():
        terms = [name] + ALIASES.get(ticker, [])
        pat = re.compile(r"(?<!\w)(" + "|".join(re.escape(t) for t in terms) + r")(?!\w)", re.I)
        m = d[d["title"].str.contains(pat)]
        m[["published", "title"]].assign(source="Moneycontrol (HF)", ticker=ticker).to_parquet(
            raw_dir() / f"hfmc_{ticker}.parquet", index=False)
        print(ticker, len(m))


def score() -> None:
    """FinBERT on headlines not scored yet -> raw/news_rss/scored.parquet."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    out = raw_dir() / "scored.parquet"
    old = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["title"])
    files = [f for f in raw_dir().glob("*_*.parquet") if f.name != "scored.parquet"]
    allh = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).drop_duplicates(["ticker", "published", "title"])
    todo = allh[~allh["title"].isin(set(old["title"]))]
    # Newest first, so today's headlines are scored even when an old backlog remains.
    titles = todo.sort_values("published", ascending=False)["title"].drop_duplicates().tolist()
    total = len(titles)
    cap = int(os.environ.get("NEWS_SCORE_MAX", "0") or 0)  # 0 = no cap; daily run sets one
    if cap:
        titles = titles[:cap]
    print(f"{len(allh)} headlines, {total} new titles to score, {len(titles)} this run", flush=True)
    if titles:
        tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")  # nosec B615
        model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").eval()  # nosec B615
        torch.set_num_threads(3)
        labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
        res = []

        def save() -> None:
            # Checkpoint: a killed run keeps everything scored so far.
            nonlocal old, res
            if res:
                new = todo.merge(pd.DataFrame(res), on="title", how="inner")
                old = pd.concat([old, new], ignore_index=True)
                old.to_parquet(out, index=False)
                res = []

        for i in range(0, len(titles), 64):
            batch = titles[i:i + 64]
            with torch.no_grad():
                enc = tok(batch, padding=True, truncation=True, max_length=64, return_tensors="pt")
                p = torch.softmax(model(**enc).logits, dim=-1).numpy()
            for t, row in zip(batch, p):
                d = dict(zip(labels, row))
                res.append({"title": t, "tone": float(d.get("positive", 0) - d.get("negative", 0))})
            if i % 3200 == 0:
                save()
                print(f"scored {i}/{len(titles)}", flush=True)
        save()
    print("score: done")


def build() -> None:
    s = pd.read_parquet(raw_dir() / "scored.parquet")
    s["date"] = pd.to_datetime(s["published"]).dt.normalize()
    df = s.groupby(["ticker", "date"]).agg(tone=("tone", "mean"), articles=("title", "size")).reset_index()
    df.to_parquet(paths.data_dir() / "news.parquet", index=False)
    print("wrote", df.shape)


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"fetch": fetch, "recent": lambda: fetch(True), "hf": ingest_hf, "score": score, "build": build}[cmd]()
