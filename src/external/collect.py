"""Daily collectors. Only sources enabled in config/external_sources.json run (see brain/SOURCES.md)."""

from __future__ import annotations

import io
import json
import time
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd
import requests

from src.external import parse, store

ROOT = Path(__file__).resolve().parents[2]
UA = {"User-Agent": "Mozilla/5.0 (Sensei research collector; one request per feed per day)"}


def _universe_symbols() -> set[str]:
    from src.data.nifty50 import backtest_universe

    return {t.replace(".NS", "") for t in backtest_universe()}


UNIVERSE_SYMBOLS = _universe_symbols()


def config() -> dict:
    return json.loads((ROOT / "config" / "external_sources.json").read_text())


def _get(url: str, tries: int = 3) -> requests.Response:
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=30)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
            if r.status_code in (403, 404):
                break
        except requests.RequestException as e:
            last = str(e)
        time.sleep(2 ** i)
    raise RuntimeError(last or "failed")


def nse_deals(con) -> int:
    cfg = config()["nse_deals"]
    if not cfg.get("enabled"):
        return 0
    total = 0
    for kind, url in cfg["files"].items():
        try:
            df = pd.read_csv(io.StringIO(_get(url).text))
        except Exception as e:  # noqa: BLE001
            store.log(con, f"nse_{kind}", "error", 0, str(e))
            continue
        df.columns = [c.strip() for c in df.columns]
        # keep only Sensei's 58 stocks: the state branch is public and the client column can name individuals
        df = df[df["Symbol"].str.strip().isin(UNIVERSE_SYMBOLS)]
        out = pd.DataFrame({"kind": kind, "deal_date": pd.to_datetime(df["Date"], format="%d-%b-%Y").dt.date,
                            "symbol": df["Symbol"].str.strip(), "security": df["Security Name"].str.strip(),
                            "client": df["Client Name"].str.strip(), "side": df["Buy/Sell"].str.strip(),
                            "qty": pd.to_numeric(df["Quantity Traded"], errors="coerce").astype("Int64"),
                            "price": pd.to_numeric(df["Trade Price / Wght. Avg. Price"], errors="coerce"),
                            "collected_at": store.now_utc()})
        n = store.insert_new(con, "nse_deals", out, ["kind", "deal_date", "symbol", "client", "side", "qty", "price"])
        store.log(con, f"nse_{kind}", "ok", n)
        total += n
    return total


def parse_rss(xml_text: str) -> list[dict]:
    head = xml_text[:4096].upper()
    if "<!DOCTYPE" in head or "<!ENTITY" in head:  # no DTD -> no entity-expansion attack
        raise ValueError("feed declares a DTD; refused")
    root = ET.fromstring(xml_text)  # nosec B314
    items = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        link = (it.findtext("link") or "").strip()
        pub = it.findtext("pubDate")
        try:
            published = pd.Timestamp(parsedate_to_datetime(pub)).tz_convert("UTC").tz_localize(None) if pub else pd.NaT
        except (TypeError, ValueError):
            published = pd.NaT
        if title:
            items.append({"title": title, "link": link, "published": published})
    return items


def rss(con) -> int:
    total = 0
    for name, f in config()["rss"].items():
        if not f.get("enabled"):
            continue
        try:
            items = parse_rss(_get(f["url"]).text)
        except Exception as e:  # noqa: BLE001
            store.log(con, f"rss_{name}", "error", 0, str(e))
            continue
        now = store.now_utc()
        df = pd.DataFrame([{"id": store.hid(i["link"], i["title"]), "source": name, "title": i["title"], "link": i["link"],
                            "published": i["published"], "collected_at": now} for i in items])
        n = store.insert_new(con, "headlines", df, ["id"]) if len(df) else 0
        store.log(con, f"rss_{name}", "ok", n)
        total += n
    return total


def extract_calls(con) -> int:
    """Parse headlines that have no broker_calls row yet (one attempt per headline: parsed or not)."""
    todo = con.execute("""SELECT h.* FROM headlines h WHERE h.id NOT IN (SELECT headline_id FROM broker_calls)
                          AND h.id NOT IN (SELECT note FROM collect_log WHERE source = 'parse_skip')""").fetchdf()
    rows = []
    for _, h in todo.iterrows():
        call, src = parse.extract(h["title"])
        if call is None:
            store.log(con, "parse_skip", "none", 0, h["id"])
            continue
        lag = (h["collected_at"] - h["published"]).total_seconds() / 86400 if pd.notna(h["published"]) else None
        rows.append({"headline_id": h["id"], "ticker": call.ticker, "action": call.action, "target": call.target,
                     "broker": call.broker, "horizon_days": call.horizon_days, "extractor": src,
                     "published": h["published"], "collected_at": h["collected_at"],
                     "pit_ok": bool(lag is not None and -0.1 <= lag <= store.PIT_DAYS)})
    return store.insert_new(con, "broker_calls", pd.DataFrame(rows), ["headline_id"]) if rows else 0
