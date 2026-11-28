"""Daily external-data collection (Phase 4). Sources and their access decisions: brain/SOURCES.md.

    python scripts/collect_external.py daily       # NSE bulk/block deals + enabled RSS feeds + call extraction
    python scripts/collect_external.py benchmark   # Sensei vs analysts, last 90 days -> results/external/benchmark.json

Set GROQ_API_KEY (free tier) to let headlines the regex cannot fully parse go through the LLM extractor.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.external import benchmark, collect, store  # noqa: E402
from src.utils import paths  # noqa: E402

OUT = paths.results_dir("external")


def cmd_daily(_a) -> int:
    con = store.connect()
    n1 = collect.nse_deals(con)
    n2 = collect.rss(con)
    n3 = collect.extract_calls(con)
    enabled = [k for k, v in collect.config()["rss"].items() if v.get("enabled")]
    con.close()
    print(f"nse deals +{n1}, headlines +{n2} (feeds enabled: {enabled or 'none'}), broker calls +{n3}")
    return 0


def cmd_benchmark(_a) -> int:
    from src.etl.store import read_prices_parquet
    from src.forecast import calls

    bars = read_prices_parquet(paths.prices_parquet(), columns=["ticker", "date", "open", "close"])
    bars = bars[bars["ticker"].str.endswith(".NS")]
    ext, sc = store.connect(), calls.connect()
    res = benchmark.build(ext, sc, bars, pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize())
    ext.close()
    sc.close()
    res["at"] = str(pd.Timestamp.now(tz="UTC"))
    (OUT / "benchmark.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["daily", "benchmark"])
    a = ap.parse_args()
    return {"daily": cmd_daily, "benchmark": cmd_benchmark}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
