"""Evening pipeline after the NSE close (cloud: .github/workflows/sensei.yml; also runs on the PC).

fetch prices -> load state -> score matured calls -> today's calls -> paper portfolio -> external collectors
-> (Fridays: drift monitor, Sensei vs analysts, weekly report) -> site JSON -> save state -> Telegram alerts.

Each step is retried with backoff and isolated: a failed step is recorded in site/status.json and reported on
Telegram, and the steps that depend on it are skipped. Calls are never published from stale or partial prices
(forecast_live.py precompute refuses them).

GitHub starts scheduled runs hours late (2 to 22 hours in Dec 2026), so the workflow schedules several attempts per
evening. The first one that publishes wins; the others see that today's calls are out and stop at once. Calls that
still reach the public after 09:15 IST on their first trading day are void (src/forecast/publication.py).

    python scripts/evening.py               # full run
    python scripts/evening.py --no-ingest   # use the existing prices file (local testing)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.delivery import publish, telegram  # noqa: E402
from src.utils import paths  # noqa: E402

PY = sys.executable


def step_ok(r) -> bool:
    """A step succeeded if it returned None, True or the exit code 0. (`r in (0, True)` would accept 1, because 1 == True.)"""
    return r is None or r is True or (type(r) is int and r == 0)


def run(cmd: list[str], tries: int = 3, ok_codes=(0,)) -> int:
    rc = 1
    for i in range(tries):
        rc = subprocess.call([PY, *cmd], cwd=ROOT)
        if rc in ok_codes:
            return rc
        time.sleep(30 * (i + 1))
    return rc


def published_today(today) -> bool:
    """True if an earlier attempt of the same evening already finished cleanly with today's calls."""
    st, latest = publish.read_site("status") or {}, publish.read_site("calls_latest") or {}
    return bool(st.get("ok") and str(st.get("finished", ""))[:10] == str(today) and latest.get("asof") == str(today))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ingest", action="store_true")
    a = ap.parse_args()
    paths.setup_env()
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    if not a.no_ingest and published_today(now.date()):
        print(f"[evening] calls for {now.date()} are already published; nothing to do")
        return 0
    status = {"started": str(now), "steps": {}, "ok": True}

    def step(name, fn, required=True):
        t0 = time.time()
        try:
            r = fn()
            ok = step_ok(r)
            status["steps"][name] = {"ok": ok, "rc": r if isinstance(r, int) else None, "s": round(time.time() - t0)}
        except Exception:  # noqa: BLE001
            ok = False
            status["steps"][name] = {"ok": False, "error": traceback.format_exc()[-1500:], "s": round(time.time() - t0)}
        if not ok and required:
            status["ok"] = False
        print(f"[evening] {name}: {'ok' if ok else 'FAILED'}", flush=True)
        return ok

    home = paths.home()
    if not a.no_ingest:
        step("ingest", lambda: run(["scripts/ingest.py", "--full-refresh", "--start", "2005-01-01",
                                    "--db", str(home / "data" / "market.duckdb"),
                                    "--parquet", str(paths.prices_parquet())]))
    from src.etl.store import read_prices_parquet
    from src.external import store as xstore
    from src.forecast import calls, publication

    def publications(c):
        return publication.table(c, publication.sessions(read_prices_parquet(paths.prices_parquet(), columns=["ticker", "date"])))

    def load():
        c, x = calls.connect(), xstore.connect()
        n = publish.load_state(c, x)
        c.close()
        x.close()
        print("state rows:", n)

    have_state = step("load_state", load)
    if not have_state:  # never write over the saved state from an empty database
        status["ok"] = False
    else:
        step("score", lambda: run(["scripts/forecast_live.py", "score"], tries=2))
        prev = publish.read_site("calls_latest")
        rc_pre = {}

        def pre():
            rc_pre["rc"] = run(["scripts/forecast_live.py", "precompute"], tries=1, ok_codes=(0, 3))
            return 0 if rc_pre["rc"] in (0, 3) else rc_pre["rc"]

        step("precompute", pre)
        published = rc_pre.get("rc") == 0
        status["published"] = published
        latest_f = paths.results_dir("forecast", "live") / "calls_latest.json"
        if published and latest_f.exists():
            if prev:
                publish.write_site("calls_prev", prev)
            shutil.copy2(latest_f, publish.state_dir() / "site" / "calls_latest.json")

        def paper():
            from src.forecast.paper import run as paper_run

            c = calls.connect()
            cl = c.execute("SELECT signal_date, ticker, label, S, target, stop, h FROM calls").fetchdf()
            ok = pd.to_datetime(cl["signal_date"]).isin(publication.on_time_dates(publications(c)))
            c.close()
            px = read_prices_parquet(paths.prices_parquet(), columns=["ticker", "date", "open", "high", "low", "close"])
            nifty = px[px["ticker"] == "^NSEI"].set_index("date")[["open", "close"]]
            stocks = px[px["ticker"].str.endswith(".NS")]
            # a call published after the open could not have been bought at that open, so it is not traded
            res = paper_run(cl[ok], stocks, nifty)
            res["with_late_calls"] = paper_run(cl, stocks, nifty)["stats"]
            res["disclaimer"] = publish.DISCLAIMER
            publish.write_site("paper", res)

        step("paper", paper, required=False)
        step("external", lambda: run(["scripts/collect_external.py", "daily"], tries=2), required=False)
        if now.day_name() == "Friday":
            step("monitor", lambda: run(["scripts/forecast_live.py", "monitor"], tries=1, ok_codes=(0, 2)), required=False)
            step("benchmark", lambda: run(["scripts/collect_external.py", "benchmark"], tries=1), required=False)

        def export():
            c = calls.connect()
            pubs = publications(c)
            publish.write_site("scorecard", publish.scorecard(c, pubs))
            publish.write_site("publications", {"rule": publication.RULE, "rows": publication.site_rows(pubs)})
            day = c.execute("SELECT max(exit_date) FROM scores").fetchone()[0]
            al = publish.alerts(c, day, pubs) if day else []
            publish.write_site("alerts", {"day": str(day) if day else None, "rows": al})
            c.close()
            for src, name in ((paths.results_dir("forecast", "live") / "monitor.json", "monitor"),
                              (paths.results_dir("external") / "benchmark.json", "benchmark")):
                if src.exists():
                    publish.write_site(name, json.loads(src.read_text()))

        step("export", export)

        def save():
            c, x = calls.connect(), xstore.connect()
            publish.dump_state(c, x)
            c.close()
            x.close()

        step("save_state", save)
    status["finished"] = str(pd.Timestamp.now(tz="Asia/Kolkata"))
    publish.write_site("status", status)
    al = publish.read_site("alerts", {}) or {}
    if al.get("rows") and al.get("day") == str(now.date()):
        telegram.send(publish.alerts_text(al["rows"], al["day"]))
    failed = [k for k, v in status["steps"].items() if not v["ok"]]
    if failed:
        telegram.send(f"Sensei evening run {now.date()}: FAILED steps: {', '.join(failed)}. "
                      "Calls are not published from stale data; see site/status.json.")
    return 0 if status["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
