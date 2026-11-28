"""Broker-call extraction from headlines into a Pydantic schema.

1. Regex (always): stock (our 58 names + common aliases), action word, "target Rs X", broker.
2. Groq LLM (optional, free tier): only when GROQ_API_KEY is set and the regex found a stock but no action
   or target. The model must return JSON matching BrokerCall; anything else is dropped.
The raw headline and URL are always kept by the caller.
"""

from __future__ import annotations

import json
import os
import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from src.data.nifty50 import FORMER_CONSTITUENTS, NIFTY_50

Action = Literal["buy", "sell", "hold"]


class BrokerCall(BaseModel):
    ticker: str
    action: Action
    target: float | None = Field(default=None, gt=0)
    broker: str | None = None
    horizon_days: int | None = Field(default=None, gt=0, le=1000)

    @field_validator("ticker")
    @classmethod
    def known(cls, v: str) -> str:
        if v not in TICKERS:
            raise ValueError(f"unknown ticker {v}")
        return v


# "BSE" alone would match every "BSE Sensex" headline: only "BSE Ltd" / "BSE shares" count
ALIASES = {**{k: v for k, v in {**NIFTY_50, **FORMER_CONSTITUENTS}.items() if k != "BSE"}, **{
    "BSE Ltd": "BSE.NS", "BSE shares": "BSE.NS", "BSE share": "BSE.NS",
    "Adani Ent": "ADANIENT.NS", "Apollo Hospital": "APOLLOHOSP.NS", "Airtel": "BHARTIARTL.NS",
    "Bharti": "BHARTIARTL.NS", "BEL": "BEL.NS", "Coal India": "COALINDIA.NS", "Dr Reddy": "DRREDDY.NS",
    "Dr. Reddy": "DRREDDY.NS", "Eicher": "EICHERMOT.NS", "Zomato": "ETERNAL.NS", "HCL Tech": "HCLTECH.NS",
    "HCLTech": "HCLTECH.NS", "HUL": "HINDUNILVR.NS", "IndiGo": "INDIGO.NS", "Interglobe": "INDIGO.NS",
    "Jio Financial Services": "JIOFIN.NS", "JSW Steel": "JSWSTEEL.NS", "Kotak Bank": "KOTAKBANK.NS",
    "Kotak Mahindra": "KOTAKBANK.NS", "L&T": "LT.NS", "Larsen": "LT.NS", "M&M": "M&M.NS", "Mahindra and Mahindra": "M&M.NS",
    "Maruti": "MARUTI.NS", "Nestle": "NESTLEIND.NS", "Power Grid Corp": "POWERGRID.NS", "Reliance": "RELIANCE.NS",
    "RIL": "RELIANCE.NS", "State Bank of India": "SBIN.NS", "State Bank": "SBIN.NS", "Sun Pharmaceutical": "SUNPHARMA.NS",
    "Tata Consumer Products": "TATACONSUM.NS", "Tata Motors": "TMPV.NS", "TechM": "TECHM.NS", "Titan Company": "TITAN.NS",
    "UltraTech": "ULTRACEMCO.NS", "Divis Lab": "DIVISLAB.NS", "Divi's": "DIVISLAB.NS", "Hero Moto": "HEROMOTOCO.NS",
    "IndusInd": "INDUSINDBK.NS", "LTIMindtree": "LTM.NS", "Infy": "INFY.NS", "Asian Paint": "ASIANPAINT.NS",
    "Shriram Fin": "SHRIRAMFIN.NS", "Max Health": "MAXHEALTH.NS", "Hindalco Industries": "HINDALCO.NS",
}}
TICKERS = set(ALIASES.values())
_NAMES = sorted(ALIASES, key=len, reverse=True)  # longest first: "Bajaj Finserv" before "Bajaj Fin..."
_NAME_RE = re.compile(r"(?<![A-Za-z])(" + "|".join(re.escape(n) for n in _NAMES) + r")(?![A-Za-z])", re.I)
_ACTION = {"buy": "buy", "accumulate": "buy", "add": "buy", "outperform": "buy", "overweight": "buy",
           "sell": "sell", "reduce": "sell", "underperform": "sell", "underweight": "sell",
           "hold": "hold", "neutral": "hold", "equal-weight": "hold"}
_ACTION_RE = re.compile(r"\b(" + "|".join(re.escape(a) for a in _ACTION) + r")\b", re.I)
_TARGET_RE = re.compile(r"(?:target|tp|price target|target price)\D{0,15}?(?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d+)?)", re.I)
_BROKER_RE = re.compile(r"(?::\s*|says\s+|-\s*|by\s+)([A-Z][A-Za-z&.' ]{2,40}?(?:Securities|Capital|Financial|Broking|"
                        r"Oswal|Sachs|Stanley|Jefferies|Nomura|CLSA|Macquarie|Bernstein|Citi|HSBC|Kotak|ICICI|Emkay|"
                        r"Nuvama|Ambit|Elara|Prabhudas|Lilladher|Sharekhan|Anand Rathi|Axis|JM|Motilal)[A-Za-z ]*)", re.I)


def find_ticker(title: str) -> str | None:
    hits = {ALIASES[_canon(m.group(1))] for m in _NAME_RE.finditer(title)}
    return hits.pop() if len(hits) == 1 else None  # ambiguous (two stocks) -> no call


def _canon(name: str) -> str:
    for n in _NAMES:
        if n.lower() == name.lower():
            return n
    return name


def regex_parse(title: str) -> dict:
    out = {"ticker": find_ticker(title), "action": None, "target": None, "broker": None}
    a = _ACTION_RE.search(title)
    if a:
        out["action"] = _ACTION[a.group(1).lower()]
    t = _TARGET_RE.search(title)
    if t:
        try:
            out["target"] = float(t.group(1).replace(",", ""))
        except ValueError:
            pass
    b = _BROKER_RE.search(title)
    if b:
        out["broker"] = b.group(1).strip()
    return out


def llm_parse(title: str, timeout: int = 20) -> dict | None:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return None
    import requests

    model = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
    prompt = ("Extract a stock broker recommendation from this Indian market headline. Reply with JSON only: "
              '{"ticker": NSE symbol with .NS or null, "action": "buy"|"sell"|"hold"|null, "target": number or null, '
              '"broker": string or null, "horizon_days": integer or null}. Headline: ' + json.dumps(title))
    try:
        r = requests.post("https://api.groq.com/openai/v1/chat/completions", timeout=timeout,
                          headers={"Authorization": f"Bearer {key}"},
                          json={"model": model, "temperature": 0, "response_format": {"type": "json_object"},
                                "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        return json.loads(r.json()["choices"][0]["message"]["content"])
    except Exception as e:  # noqa: BLE001
        print(f"[parse] groq failed: {e}")
        return None


def extract(title: str) -> tuple[BrokerCall | None, str]:
    """Returns (call or None, extractor name)."""
    r = regex_parse(title)
    src = "regex"
    if r["ticker"] and not (r["action"] and r["target"]):
        g = llm_parse(title)
        if g:
            g["ticker"] = r["ticker"]  # the stock always comes from our own matcher
            r = {**r, **{k: v for k, v in g.items() if v is not None and k != "ticker"}}
            src = f"groq:{os.environ.get('GROQ_MODEL', 'llama-3.1-8b-instant')}"
    if not (r["ticker"] and r["action"]):
        return None, src
    try:
        return BrokerCall(**{k: r.get(k) for k in ("ticker", "action", "target", "broker", "horizon_days")}), src
    except ValidationError:
        return None, src
