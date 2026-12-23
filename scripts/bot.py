"""Sensei Telegram bot (a separate bot from Naman). Reads only the state dir (SENSEI_STATE), never prices.

OPTIONAL, currently OFF (owner's choice 2026-11-28): without TELEGRAM_BOT_TOKEN nothing is sent; `weekly`
still writes site/weekly.md and e-mails it when the SMTP secrets exist. Turn on: see .github/workflows/sensei.yml.

    python scripts/bot.py brief                 # 08:45 IST morning brief
    python scripts/bot.py weekly                # Sunday report (Telegram + optional e-mail) -> site/weekly.md
    python scripts/bot.py poll                  # answer commands and button taps since the last poll
    python scripts/bot.py prereg brain/PREREG/x.md   # ask the owner to approve a pre-registration (buttons)
    python scripts/bot.py notify "text"

Commands: /stock TCS, /watch add TCS, /watch remove TCS, /watch list, /top, /scorecard, /help.
Only the owner's chat (TELEGRAM_CHAT_ID) is answered; other chats are ignored.
Approvals are stored in bot/approvals.json with the file's sha256 at the time of the tap; a file that changes
afterwards no longer matches its approval (checked by audit).
"""

from __future__ import annotations

import hashlib
import json
import os
import smtplib
import sys
from email.message import EmailMessage
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.delivery import publish, telegram  # noqa: E402

HELP = ("/stock TCS: today's call for one stock\n/top: top 5 bullish and bearish\n/scorecard: live hit rates\n"
        "/watch add TCS | /watch remove TCS | /watch list\n" + publish.DISCLAIMER)


def _cards() -> list[dict]:
    return (publish.read_site("calls_latest") or {}).get("stocks", [])


def _ticker(arg: str) -> str:
    t = arg.strip().upper()
    return t if t.endswith(".NS") else t + ".NS"


def _late_note(sc: dict) -> str:
    n = (sc.get("excluded") or {}).get("scored", 0)
    return (f"\nNot counted: {n} scored calls that were published after 09:15 IST on their first trading day "
            f"({sc['scored_dates'] - sc['on_time_dates']} of {sc['scored_dates']} dates).") if n else ""


def scorecard_text() -> str:
    sc = publish.read_site("scorecard") or {}
    if not sc.get("scored"):
        return "No calls have been scored yet (a call is scored 5 sessions after it is made)." + _late_note(sc)
    rows = "\n".join(f"  {r['label']}: {r['n']} calls, target first {r['target_first']:.0%}, stop first "
                     f"{r['stop_first']:.0%}, mean net {r['mean_net']:+.2%}" for r in sc["by_label"])
    return (f"Live scorecard ({sc['scored']} scored calls, net of 0.30% round trip):\n{rows}{_late_note(sc)}\n"
            f"{publish.DISCLAIMER}")


def handle(text: str, st: dict) -> str:
    parts = text.strip().split()
    cmd = parts[0].split("@")[0].lower() if parts else ""
    if cmd == "/stock" and len(parts) > 1:
        c = next((c for c in _cards() if c["ticker"] == _ticker(parts[1])), None)
        return publish.stock_text(c) if c else f"{parts[1].upper()} is not one of Sensei's 58 stocks (or no calls yet)."
    if cmd == "/top":
        return publish.top_text(_cards()) + "\n" + publish.DISCLAIMER if _cards() else "No calls yet."
    if cmd == "/scorecard":
        return scorecard_text()
    if cmd == "/watch":
        sub = parts[1].lower() if len(parts) > 1 else "list"
        wl = st.setdefault("watchlist", [])
        if sub in ("add", "remove") and len(parts) > 2:
            t = _ticker(parts[2])
            if t not in {c["ticker"] for c in _cards()}:
                return f"{parts[2].upper()} is not one of Sensei's 58 stocks."
            if sub == "add" and t not in wl:
                wl.append(t)
            if sub == "remove" and t in wl:
                wl.remove(t)
        return "Watchlist: " + (", ".join(x.replace(".NS", "") for x in wl) or "empty")
    return HELP


def cmd_poll() -> int:
    st = publish.bot_state()
    owner = telegram.owner_chat()
    ups = telegram.updates(st.get("offset"))
    for u in ups:
        st["offset"] = u["update_id"] + 1
        if "callback_query" in u:
            cb = u["callback_query"]
            if str(cb["message"]["chat"]["id"]) != str(owner):
                continue
            telegram.answer_callback(cb["id"], record_decision(cb.get("data", "")))
            continue
        m = u.get("message") or {}
        if str((m.get("chat") or {}).get("id")) != str(owner) or not m.get("text"):
            continue
        telegram.send(handle(m["text"], st))
    publish.save_bot_state(st)
    print(f"handled {len(ups)} updates")
    return 0


# ------------------------------------------------------------------ pre-registration approval

def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cmd_prereg(file: str) -> int:
    p = (ROOT / file).resolve()
    sha = _sha(p)
    pend_f = publish.state_dir() / "bot" / "pending.json"
    pend = json.loads(pend_f.read_text()) if pend_f.exists() else {}
    pend[sha[:16]] = {"file": str(p.relative_to(ROOT)).replace("\\", "/"), "sha256": sha,
                      "asked_at": str(pd.Timestamp.now(tz="UTC"))}
    pend_f.write_text(json.dumps(pend, indent=1))
    head = p.read_text(encoding="utf-8")[:1500]
    telegram.send(f"Approve pre-registration {pend[sha[:16]]['file']} (sha {sha[:12]})?\n\n{head}",
                  buttons=[[{"text": "Approve", "callback_data": f"pr:a:{sha[:16]}"},
                            {"text": "Reject", "callback_data": f"pr:r:{sha[:16]}"}]])
    return 0


def record_decision(data: str) -> str:
    try:
        _, d, key = data.split(":")
    except ValueError:
        return "unknown button"
    pend_f = publish.state_dir() / "bot" / "pending.json"
    pend = json.loads(pend_f.read_text()) if pend_f.exists() else {}
    if key not in pend:
        return "This request is no longer open."
    item = pend.pop(key)
    appr_f = publish.state_dir() / "bot" / "approvals.json"
    appr = json.loads(appr_f.read_text()) if appr_f.exists() else []
    appr.append({**item, "decision": "approved" if d == "a" else "rejected", "at": str(pd.Timestamp.now(tz="UTC"))})
    appr_f.write_text(json.dumps(appr, indent=1))
    pend_f.write_text(json.dumps(pend, indent=1))
    return f"{item['file']}: {'approved and frozen' if d == 'a' else 'rejected'}"


# ------------------------------------------------------------------ scheduled messages

def cmd_brief() -> int:
    latest = publish.read_site("calls_latest")
    status = publish.read_site("status") or {}
    if not latest:
        telegram.send("Sensei: no calls have been published yet.")
        return 0
    age = (pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize() - pd.Timestamp(latest["asof"])).days
    al = publish.read_site("alerts", {}) or {}
    text = publish.brief_text(latest, publish.read_site("calls_prev"), publish.bot_state().get("watchlist", []),
                              {"yesterday": al.get("rows", [])})
    if age > 4 or not status.get("ok", True):
        text = (f"WARNING: the newest calls are from {latest['asof']} ({age} days old) or the last evening run "
                f"failed: {[k for k, v in status.get('steps', {}).items() if not v['ok']]}\n\n") + text
    telegram.send(text)
    return 0


def weekly_markdown() -> str:
    sc = publish.read_site("scorecard") or {}
    mon = publish.read_site("monitor") or {}
    bm = publish.read_site("benchmark") or {}
    pp = (publish.read_site("paper") or {}).get("stats", {})
    from src.forecast.signals import LEGEND

    L = [f"# Sensei weekly report ({pd.Timestamp.now(tz='Asia/Kolkata').date()})", "", f"> {publish.DISCLAIMER}", "",
         f"How to read labels: {LEGEND}", "",
         "## Live scorecard (5-session calls, net of 0.30% round trip)", ""]
    if sc.get("scored"):
        L += ["| label | calls | target first | stop first | mean net |", "|---|---|---|---|---|"]
        L += [f"| {r['label']} | {r['n']} | {r['target_first']:.1%} | {r['stop_first']:.1%} | {r['mean_net']:+.2%} |"
              for r in sc["by_label"]]
    else:
        L.append("No on-time live call has been scored yet.")
    ex = sc.get("excluded") or {}
    if ex.get("scored"):
        L += ["", f"{sc['rule']} On time: {sc['on_time_dates']} of {sc['scored_dates']} scored dates.", "",
              "| void calls, not counted above | calls | target first | stop first | mean net |", "|---|---|---|---|---|"]
        L += [f"| {r['label']} | {r['n']} | {r['target_first']:.1%} | {r['stop_first']:.1%} | {r['mean_net']:+.2%} |"
              for r in ex["by_label"]]
    L += ["", "## Calibration monitor", "", "All published calls, late ones included: every probability is computed from "
          "prices up to the signal date, so a late publication does not change it.", ""]
    if mon.get("checks"):
        L += ["| probability | ECE (live) | PSI vs CV | flag |", "|---|---|---|---|"]
        for k, v in mon["checks"].items():
            ece = f"{v['ece']:.3f}" if v.get("ece") is not None else f"– (< 50 scored)"
            psi = f"{v['psi']:.3f}" if v.get("psi") is not None else "–"
            L.append(f"| {k} | {ece} | {psi} | {'DRIFT' if v['flag'] else 'ok'} |")
    else:
        L.append("Not run yet (runs on Fridays).")
    L += ["", "## Sensei vs analysts (last 90 days)", ""]
    if bm.get("rows"):
        L += ["| group | calls | matured (5) | mean excess (5) | hit (5) | matured (21) | mean excess (21) |",
              "|---|---|---|---|---|---|---|"]
        f = lambda x: "–" if x is None else f"{x:+.2%}"  # noqa: E731
        g = lambda x: "–" if x is None else f"{x:.0%}"  # noqa: E731
        L += [f"| {r['group']} | {r['calls']} | {r['matured_5']} | {f(r['mean_excess_5'])} | {g(r['hit_5'])} | "
              f"{r['matured_21']} | {f(r['mean_excess_21'])} |" for r in bm["rows"]]
    else:
        L.append("No calls in the window yet (publisher feeds are disabled until their terms are reviewed: brain/SOURCES.md).")
    L += ["", "## Paper portfolio", ""]
    if pp.get("days"):
        L.append(f"On-time calls only, both from the open of {pp['start']}: {pp['return']:+.2%} vs Nifty "
                 + (f"{pp['nifty_return']:+.2%}" if pp.get("nifty_return") is not None else "n/a") + "; max drawdown "
                 + f"{pp['max_drawdown']:.2%}; {pp['trades']} closed trades"
                 + (f", {pp['win_rate']:.0%} winners." if pp.get("win_rate") is not None else "."))
    else:
        L.append("No trades yet.")
    return "\n".join(L) + "\n"


def cmd_weekly() -> int:
    md = weekly_markdown()
    (publish.state_dir() / "site" / "weekly.md").write_text(md, encoding="utf-8")
    telegram.send(md.replace("|", " ").replace("---", ""))
    host, user, pw, to = (os.environ.get(k) for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASS", "REPORT_EMAIL"))
    if host and user and pw and to:
        msg = EmailMessage()
        msg["Subject"], msg["From"], msg["To"] = "Sensei weekly report", user, to
        msg.set_content(md)
        with smtplib.SMTP_SSL(host, int(os.environ.get("SMTP_PORT", "465")), timeout=30) as s:
            s.login(user, pw)
            s.send_message(msg)
        print("e-mailed to REPORT_EMAIL")
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    c = sys.argv[1]
    if c == "poll":
        return cmd_poll()
    if c == "brief":
        return cmd_brief()
    if c == "weekly":
        return cmd_weekly()
    if c == "prereg" and len(sys.argv) > 2:
        return cmd_prereg(sys.argv[2])
    if c == "notify" and len(sys.argv) > 2:
        telegram.send(" ".join(sys.argv[2:]))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
