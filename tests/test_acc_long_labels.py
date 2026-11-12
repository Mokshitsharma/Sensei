import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_long_labels_match_path_method(monkeypatch, tmp_path):
    monkeypatch.setenv("SENSEI_HOME", str(tmp_path))
    import scripts.acc_run as A
    from src.acc import trades as TR

    rng = np.random.default_rng(0)
    rows = []
    for t in ("A.NS", "B.NS"):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 300)))
        o = c * np.exp(rng.normal(0, 0.005, 300))
        hi = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.01, 300)))
        lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.01, 300)))
        rows.append(pd.DataFrame({"ticker": t, "date": pd.bdate_range("2020-01-01", periods=300),
                                  "open": o, "high": hi, "low": lo, "close": c}))
    p = pd.concat(rows, ignore_index=True)
    p["sigma"] = 0.02
    h = 30
    q = p.copy()
    A._long_labels(q, h)
    fb = TR.forward_bars(p, h)
    for k in A.ALL_KS:
        d = k * 0.02 * np.sqrt(h) * np.ones(len(p))
        for side in ("up", "dn"):
            exact = TR.touch(fb, side, d)
            m = np.isfinite(exact) & np.isfinite(q[f"{side}_{k}"].to_numpy())
            assert m.sum() > 400
            assert np.array_equal(exact[m], q[f"{side}_{k}"].to_numpy()[m])
            sim = TR.simulate(fb, side, d, entry="next_open")
            r = q[f"r_{side}_{k}_next_open_nostop"].to_numpy()
            mm = np.isfinite(sim["ret"].to_numpy()) & np.isfinite(r)
            ex, li = sim["ret"].to_numpy()[mm], r[mm].astype(float)
            # the light method books a later gap through the target at the target price (conservative):
            # never above the exact path result
            assert (li <= ex + 1e-5).all()
