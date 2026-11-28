"""Register every trial that ran before the trial counter existed (2026-11-28), from saved results.

Sources: results/acc/experiments.csv (cv/meta/rank_sim rows) and the ranking cv.json files
(stage_rank never wrote to experiments.csv; each of its two portfolios ls/lx counts as a trial,
because the ranking pre-registration picks the highest t across (h, portfolio)).
EV publish rules (ev|next_open|both, ev|next_open|long) per touch experiment count as 2 trials each.
Idempotent: re-running adds nothing.

    python audit/seed_trials.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.acc import mlog  # noqa: E402
from src.utils import paths  # noqa: E402

OUT = paths.results_dir("acc")


def main() -> int:
    ex = pd.read_csv(OUT / "experiments.csv")
    for _, r in ex.iterrows():
        h, stage, name = int(r["h"]), r["stage"], r["exp"]
        if stage in ("holdout", "final", "final_ev"):
            continue
        if stage == "rank_sim":
            mlog.register_trial("swing_rank", f"h{h}|rank_sim|{name}", "experiments.csv", r["ts"])
        else:
            mlog.register_trial(f"touch_h{h}", f"h{h}|{stage}|{name}", "experiments.csv", r["ts"])
    for h in (1, 5, 10, 21, 63, 126, 252):
        for d in sorted((OUT / f"h{h}").glob("*/cv.json")):
            cv = json.loads(d.read_text())
            name = d.parent.name
            if name.startswith("rank"):
                q = "swing_rank" if h <= 21 else "long_rank"
                for c in ("ls", "lx"):
                    if c in cv:
                        mlog.register_trial(q, f"h{h}|rank|{name.replace('rank_ext', 'ext').replace('rank', 'base')}|{c}",
                                            "cv.json", None)
            elif (d.parent / "ev.json").exists():
                for rule in ("ev|next_open|both", "ev|next_open|long"):
                    mlog.register_trial(f"touch_h{h}", f"h{h}|ev|{name}|{rule}", "cv.json", None)
    for q, t in sorted(json.loads(mlog.trials_file().read_text()).items()):
        print(f"{q}: {len(t)} trials")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
