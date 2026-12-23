"""Publish times of the saved calls (rules: src/forecast/publication.py). Runs in .github/workflows/sensei.yml.

    python scripts/publication.py backfill   # before the evening run: dates without a time get the committer time of
                                             # the first `sensei-data` commit that holds them
    python scripts/publication.py pushed     # right after the state push returned: stamp the new date(s)

Both only append to publications.csv in the state dir (SENSEI_STATE). calls.csv and scores.csv are never touched, and
a recorded time is never changed. Without git history (a run outside the cloud) nothing is guessed: the date stays
'unverified' and out of the headline score.
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.delivery import publish  # noqa: E402
from src.forecast import publication as P  # noqa: E402

COLS = ["signal_date", "published_at", "source", "evidence"]
csv.field_size_limit(10**8)


def _dates(text: str) -> set[str]:
    return {r["signal_date"][:10] for r in csv.DictReader(io.StringIO(text))}


def _missing(state: Path) -> list[str]:
    calls, pubs = state / "calls.csv", state / "publications.csv"
    have = _dates(pubs.read_text(encoding="utf-8")) if pubs.exists() else set()
    return sorted(_dates(calls.read_text(encoding="utf-8")) - have) if calls.exists() else []


def _append(state: Path, rows: list[dict]) -> None:
    f = state / "publications.csv"
    new = not f.exists() or f.stat().st_size == 0
    with f.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, COLS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerows(rows)


def _utc_text(t) -> str:
    return pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%d %H:%M:%S")


def _git(state: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(state), *args], capture_output=True, encoding="utf-8", errors="replace")
    return r.stdout if r.returncode == 0 else ""


def first_commits(state: Path, dates: list[str]) -> dict[str, tuple[str, str]]:
    """{signal date: (commit, committer time)} of the first commit whose calls.csv holds the date."""
    if Path(_git(state, "rev-parse", "--show-toplevel").strip() or "?").resolve() != state.resolve():
        return {}  # the state dir is not its own checkout (local run)
    todo, out = set(dates), {}
    for line in _git(state, "log", "--first-parent", "--format=%H %cI", "--", "calls.csv").splitlines():  # newest first
        sha, when = line.split(" ", 1)
        held = _dates(_git(state, "show", f"{sha}:calls.csv")) & todo
        for d in held:
            out[d] = (sha, when)
        if not held:
            break  # calls.csv only grows, so older commits hold none of these dates
    return out


def cmd_backfill(state: Path) -> int:
    miss = _missing(state)
    found = first_commits(state, miss) if miss else {}
    _append(state, [{"signal_date": d, "published_at": _utc_text(found[d][1]), "source": "commit",
                     "evidence": found[d][0]} for d in miss if d in found])
    print(f"publish times: {len(found)} backfilled from git, {len(miss) - len(found)} unverified")
    return 0


def server_time() -> tuple[pd.Timestamp, str]:
    """GitHub's clock (HTTP Date header); the runner's clock if GitHub does not answer."""
    import requests

    try:
        return pd.Timestamp(requests.head("https://api.github.com", timeout=10).headers["Date"]), "push"
    except (requests.RequestException, KeyError, ValueError):
        return pd.Timestamp.now(tz="UTC"), "push (runner clock)"


def cmd_pushed(state: Path) -> int:
    miss = _missing(state)
    if not miss:
        print("publish times: nothing new")
        return 0
    found, head = first_commits(state, miss), _git(state, "rev-parse", "HEAD").strip()
    new = [d for d in miss if found.get(d, ("",))[0] == head]  # first made public by the commit just pushed
    at, source = server_time()
    env = os.environ
    run = f"{env['GITHUB_SERVER_URL']}/{env['GITHUB_REPOSITORY']}/actions/runs/{env['GITHUB_RUN_ID']}" \
        if env.get("GITHUB_RUN_ID") else ""
    _append(state, [{"signal_date": d, "published_at": _utc_text(at), "source": source, "evidence": run} for d in new])
    site = publish.read_site("publications") or {"rule": P.RULE, "rows": []}
    for r in site["rows"]:
        if r["signal_date"] in new:
            first = r["first_session_open"]
            cal = pd.DatetimeIndex([pd.Timestamp(first).tz_localize(None).normalize()] if first else [])
            r.update(published_at=P._ist(at), source=source, evidence=run, status=P.status(r["signal_date"], at, cal)[0])
    publish.write_site("publications", site)
    print(f"publish time {at.isoformat()} recorded for {', '.join(new) or 'no new date'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["backfill", "pushed"])
    a = ap.parse_args()
    return {"backfill": cmd_backfill, "pushed": cmd_pushed}[a.cmd](publish.state_dir())


if __name__ == "__main__":
    raise SystemExit(main())
