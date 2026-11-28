"""Approved pre-registrations must not change after approval.

Reads bot/approvals.json from the state dir (SENSEI_STATE; cloud: the `sensei-data` branch) and compares each
approved file's current sha256 with the one recorded at the tap. Exit 1 if any approved file changed.

    python audit/approvals_check.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.delivery import publish  # noqa: E402


def main() -> int:
    f = publish.state_dir() / "bot" / "approvals.json"
    appr = json.loads(f.read_text()) if f.exists() else []
    bad = []
    for a in appr:
        if a["decision"] != "approved":
            continue
        p = ROOT / a["file"]
        now = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
        if now != a["sha256"]:
            bad.append({"file": a["file"], "approved_sha": a["sha256"][:12], "now": now[:12] if now else "missing"})
    print(f"{len(appr)} decisions, {len(bad)} approved files changed since approval" + (f": {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
