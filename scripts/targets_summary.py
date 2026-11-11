"""Markdown tables of price-target CV (and test, if run) results.

    python scripts/targets_summary.py            # prints; --out FILE writes it
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.targets.labels import HORIZONS, KS, LABEL_NAMES  # noqa: E402
from src.utils import paths  # noqa: E402


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _pct(v, signed=False):
    if v is None:
        return "–"
    return f"{v * 100:+.1f}" if signed else f"{v * 100:.1f}%"


def _ci(m):
    if m.get("edge_lo") is None:
        return "–"
    return f"{_pct(m['edge'], True)} ({_pct(m['edge_lo'], True)}, {_pct(m['edge_hi'], True)})"


def section(name: str, file: str) -> list[str]:
    out = [f"### {name}", "",
           "#### A: touch target (published only; k ≥ 0.5σ by construction)", "",
           "| h | n | coverage | win rate | best baseline | edge (95% CI) | avg k (σ√h) | avg distance |",
           "|---|---|---|---|---|---|---|---|"]
    rows_b, rows_c = [], []
    for h in HORIZONS:
        m = _j(paths.results_dir("targets", f"h{h}") / file)
        if not m:
            continue
        a = m["A"]["all"]
        lab = f"{h} ({LABEL_NAMES[h]})"
        if a.get("n", 0) == 0:
            out.append(f"| {lab} | 0 | 0% | nothing published | – | – | – | – |")
        else:
            out.append(f"| {lab} | {a['n']} | {_pct(a['coverage'])} | {_pct(a['win_rate'])} | "
                       f"{_pct(a['best_baseline'])} | {_ci(a)} | {a['avg_k_sigma']:.2f} | {_pct(a['avg_distance_pct'])} |")
        for x, bx in m.get("B", {}).items():
            b = bx.get("headline_≥0.5σ")
            if b:
                rows_b.append(f"| {lab} | {x.split('=')[1]} | {b['n']} | {_pct(b['win_rate'])} | "
                              f"{_pct(b['best_baseline'])} | {_ci(b)} | {b['avg_distance_sigma']:.2f} |")
            else:
                rows_b.append(f"| {lab} | {x.split('=')[1]} | <50 | – | – | – | – |")
        c = m.get("C")
        if c:
            rows_c.append(f"| {lab} | {c['n']} | {_pct(c['win_rate'])} | {_pct(c['baseline_flat_same_width'])} | "
                          f"{_ci(c)} | {_pct(c['avg_width_pct'])} | {c['avg_width_sigma']:.2f} |")
    out += ["", "#### B: close within ±X of the median price (headline: |distance| ≥ 0.5σ√h)", "",
            "| h | X | n | win rate | best baseline | edge (95% CI) | avg distance (σ√h) |",
            "|---|---|---|---|---|---|---|", *rows_b,
            "", "#### C: close inside the conformal range (80% target on CV)", "",
            "| h | n | win rate | same-width flat range | edge (95% CI) | avg width | width (σ√h) |",
            "|---|---|---|---|---|---|---|", *rows_c, ""]
    return out


def thresholds() -> list[str]:
    out = ["### Thresholds per (side, k) on CV (80% target, n ≥ max(200, 0.1% of rows))", "",
           "| h | " + " | ".join(f"{s} {k}" for s in ("up", "dn") for k in KS) + " |",
           "|---|" + "---|" * (2 * len(KS))]
    for h in HORIZONS:
        c = _j(paths.results_dir("targets", f"h{h}") / "calib.json")
        if not c:
            continue
        cells = []
        for s in ("up", "dn"):
            for k in KS:
                st = c["threshold_stats"][f"{s}_{k}"]
                if st.get("cv_win") is None:
                    cells.append(f"not reachable (base {_pct(st['base_rate'])})")
                else:
                    cells.append(f"P≥{c['thresholds'][f'{s}_{k}']:.2f}: {_pct(st['cv_win'])}, cov {_pct(st['cv_coverage'])}")
        out.append(f"| {h} | " + " | ".join(cells) + " |")
    return out + [""]


def tuning() -> list[str]:
    out = ["### Tuning", "", "| h | unique trials | best CV logloss (k=1) | best trial |", "|---|---|---|---|"]
    for h in HORIZONS:
        p = _j(paths.results_dir("targets", f"h{h}") / "params.json")
        if p:
            out.append(f"| {h} | {p['n_trials']} ({p.get('n_trials_total', '?')} total) | {p['cv_logloss']:.5f} | "
                       f"{p.get('best_trial', '?')} |")
    return out + [""]


def web_json() -> dict:
    """Compact CV + test numbers for web/ (touch targets A and range C)."""
    keep_a = ("n", "coverage", "win_rate", "best_baseline", "edge", "edge_lo", "edge_hi", "avg_distance_pct")
    keep_c = ("win_rate", "baseline_flat_same_width", "edge", "edge_lo", "edge_hi", "avg_width_pct")
    out = {"target_win": 0.8, "horizons": []}
    for h in HORIZONS:
        d = paths.results_dir("targets", f"h{h}")
        row = {"h": h, "label": LABEL_NAMES[h]}
        for name, f in (("cv", "cv_metrics.json"), ("test", "test_metrics.json")):
            m = _j(d / f)
            if m:
                row[name] = {"A": {k: m["A"]["all"].get(k) for k in keep_a},
                             "C": {k: m["C"].get(k) for k in keep_c}}
                if name == "test":
                    row["test_window"] = m["test_window"]
        out["horizons"].append(row)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--web", help="also write the compact JSON for web/ to this path")
    args = ap.parse_args()
    if args.web:
        Path(args.web).write_text(json.dumps(web_json(), indent=1), encoding="utf-8")
    lines = ["## Price targets: results", "", *tuning(), *thresholds(), *section("CV (CPCV out-of-fold, pre-test)",
                                                                              "cv_metrics.json")]
    if any((paths.results_dir("targets", f"h{h}") / "test_metrics.json").exists() for h in HORIZONS):
        lines += section("Test (one shot, 2024-09-25 onward)", "test_metrics.json")
    text = "\n".join(lines)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
