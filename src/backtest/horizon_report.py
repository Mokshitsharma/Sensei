"""Client-facing REPORT.md for a horizon backtest run."""

from __future__ import annotations

from src.horizon.features import HORIZON_LABELS


def _p(x, d=1):
    return "–" if x is None else f"{x * 100:.{d}f}%"


def _pp(x):
    return "–" if x is None else f"{x * 100:+.1f} pp"


def _ci(lo, hi, pp=False):
    if lo is None or hi is None:
        return ""
    f = (lambda v: f"{v * 100:+.1f}") if pp else (lambda v: f"{v * 100:.1f}")
    return f" [{f(lo)}, {f(hi)}]"


def verdict(m: dict, target: float) -> str:
    if not m or not m.get("n_buy"):
        return "No BUY signals issued"
    prec, edge_lo = m.get("buy_precision"), m.get("buy_edge_lo")
    beats = edge_lo is not None and edge_lo > 0
    if prec is not None and prec >= target and beats:
        return f"Meets {target:.0%} and beats base rate"
    if prec is not None and prec >= target:
        return f"≥{target:.0%}, but NOT clearly above base rate"
    if beats:
        return f"Below {target:.0%}; beats base rate"
    return f"Below {target:.0%}; no clear edge over base rate"


def build_report(run: dict) -> str:
    cfg, data = run["config"], run["data"]
    target = cfg["target_precision"]
    L = []
    L.append("# Sensei: prediction accuracy by horizon\n")
    L.append(f"Run `{run['run_id']}` · generated {run['finished_at']} · git `{run['git_sha']}`\n")
    L.append("**Not investment advice. Past performance does not guarantee future results.** "
             "Every figure below is from a walk-forward backtest: each prediction was made using only data "
             "available on its date.\n")

    L.append("## What was tested\n")
    L.append(f"- **Universe:** {data['n_stocks']} stocks: the current NIFTY 50 plus {data['n_former']} "
             "stocks that left the index since 2024. Prices from Yahoo Finance (split/dividend adjusted, "
             f"demergers back-adjusted). Trading days {data['start']} to {data['end']}.")
    L.append(f"- **Signal:** BUY when the calibrated probability that the stock beats +{cfg['cost']:.1%} over the "
             "horizon is at or above that horizon's threshold. SELL by the mirror rule. Otherwise HOLD.")
    L.append("- **Correct BUY** = the stock's return over the horizon beat the cost hurdle. **Base rate** = the share of "
             "all stock/date pairs that beat it, i.e. how often \"always BUY\" is right.")
    L.append(f"- **Walk-forward:** models retrained every {cfg['refit_every']} trading days on labels that had fully "
             f"resolved by the retrain date. Metrics are measured every {cfg['cutoff_every']} trading days.")
    L.append(f"- **Periods:** thresholds and calibration were fitted on a validation window (~{cfg['val_days'] // 252} years). "
             f"They were then applied unchanged to the most recent ~{cfg['test_days'] // 252} years with known outcomes "
             "(test). The test window was evaluated once. Validation labels all resolve before the test begins.")
    L.append(f"- **Target:** BUY precision ≥ {target:.0%} with coverage ≥ {cfg['min_coverage']:.0%} on validation.\n")

    L.append("## Results on the held-out test period\n")
    L.append("| Horizon | Test period (prediction dates) | BUY precision [95% CI] | Coverage | Base rate | Precision − base [95% CI] | SELL precision (coverage) | MAPE (flat baseline) | 10–90% band hit (width) | Verdict |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for h in cfg["horizons"]:
        r = run["horizons"].get(str(h))
        if not r:
            continue
        lab = f"{HORIZON_LABELS.get(h, h)} ({h}d)"
        sp = r["split"]
        if sp["mode"] != "held_out_test":
            L.append(f"| {lab} | none: insufficient history for a held-out test (see below) | | | | | | | | |")
            continue
        m = r["test"]
        L.append(
            f"| {lab} | {sp['test_start']} → {sp['test_end']} | {_p(m.get('buy_precision'))}"
            f"{_ci(m.get('buy_precision_lo'), m.get('buy_precision_hi'))} (n={m.get('n_buy', 0)}) | "
            f"{_p(m.get('buy_coverage'))} | {_p(m.get('base_rate'))} | {_pp(m.get('buy_edge'))}"
            f"{_ci(m.get('buy_edge_lo'), m.get('buy_edge_hi'), pp=True)} | "
            f"{_p(m.get('sell_precision'))} ({_p(m.get('sell_coverage'))}) | {_p(m.get('mape'))} ({_p(m.get('flat_mape'))}) | "
            f"{_p(m.get('interval_coverage'))} ({_p(((r.get('intervals') or {}).get('test') or {}).get('raw_10_90_width_pct'))}) | "
            f"{verdict(m, target)} |")
    L.append("")
    L.append("Coverage = share of stock/date pairs that received a BUY. A precision is only meaningful next to "
             "its base rate: in a rising market most stocks go up, so \"always BUY\" already scores high. "
             "The CI is a block bootstrap over prediction dates (stocks on the same date move together).\n")

    L.append("## Price ranges: hit rate with width\n")
    L.append("Width is the band's size as a share of the price at prediction time. A band that is hit more often "
             "but is much wider says little more. Conformal bands are fitted on validation days only.\n")
    L.append("| Horizon | Period | Raw 10–90 hit (width) | Conformal 80% hit (width) | Conformal 50% hit (width) |")
    L.append("|---|---|---|---|---|")
    for h in cfg["horizons"]:
        iv = (run["horizons"].get(str(h)) or {}).get("intervals")
        if not iv:
            continue
        for period in ("validation", "test"):
            b = iv.get(period) or {}
            if not b.get("n"):
                continue
            L.append(f"| {HORIZON_LABELS.get(h, h)} | {period} | "
                     f"{_p(b.get('raw_10_90_hit'))} ({_p(b.get('raw_10_90_width_pct'))}) | "
                     f"{_p(b.get('conformal_80_hit'))} ({_p(b.get('conformal_80_width_pct'))}) | "
                     f"{_p(b.get('conformal_50_hit'))} ({_p(b.get('conformal_50_width_pct'))}) |")
    L.append("")

    L.append("## Baselines on the test period\n")
    L.append("| Horizon | Model BUY avg return | Buy-and-hold avg return (all pairs) | SMA 50/200 BUY precision (coverage) | Direction accuracy (always-up) |")
    L.append("|---|---|---|---|---|")
    for h in cfg["horizons"]:
        r = run["horizons"].get(str(h))
        if not r or r["split"]["mode"] != "held_out_test":
            continue
        m = r["test"]
        L.append(f"| {HORIZON_LABELS.get(h, h)} | {_p(m.get('avg_return_buy'))} | {_p(m.get('avg_return_all'))} | "
                 f"{_p(m.get('sma_buy_precision'))} ({_p(m.get('sma_buy_coverage'))}) | "
                 f"{_p(m.get('direction_accuracy'))} ({_p(m.get('always_up_direction_accuracy'))}) |")
    L.append("")

    L.append("## Validation period (where thresholds were chosen)\n")
    L.append("| Horizon | Classifier (validation AUC) | Mode | Validation period | Threshold | Regime filter | BUY precision [95% CI] | Coverage | Base rate | Precision − base [95% CI] | MAPE (flat) | 10–90% band hit | Target met on validation |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for h in cfg["horizons"]:
        r = run["horizons"].get(str(h))
        if not r:
            continue
        sp, rule, m = r["split"], r["rule"], r["validation"]
        mode = "held-out test follows" if sp["mode"] == "held_out_test" else \
            "**validation only: insufficient history for held-out test; numbers are in-sample for the tuning**"
        sel = r.get("model_selection") or []
        auc = ", ".join(f"{c['kind'].upper()}{' (comparison only)' if c.get('compare_only') else ''} "
                        f"{c['validation_auc']:.3f}" for c in sel)
        clf = r.get("model_kind", "lgbm").upper() + (f" ({auc})" if auc else "")
        L.append(f"| {HORIZON_LABELS.get(h, h)} | {clf} | {mode} | {sp['val_start']} → {sp['val_end']} | "
                 f"P ≥ {rule['buy_threshold']:.2f} | {'on' if rule['use_regime'] else 'off'} | "
                 f"{_p(m.get('buy_precision'))}{_ci(m.get('buy_precision_lo'), m.get('buy_precision_hi'))} | "
                 f"{_p(m.get('buy_coverage'))} | {_p(m.get('base_rate'))} | {_pp(m.get('buy_edge'))}"
                 f"{_ci(m.get('buy_edge_lo'), m.get('buy_edge_hi'), pp=True)} | {_p(m.get('mape'))} ({_p(m.get('flat_mape'))}) | "
                 f"{_p(m.get('interval_coverage'))} | {'yes' if rule['buy_target_met'] else 'no'} |")
    L.append("")

    L.append("## Limitations\n")
    L.append("- **Survivorship bias:** the universe is today's NIFTY 50 plus stocks that left since 2024. It does not "
             "include stocks that left earlier or stocks that fell out of the large-cap set. This flatters long-horizon "
             "returns and base rates. Point-in-time index membership was not available.")
    L.append("- **Overlapping outcomes:** consecutive 2-week cutoffs share most of a long horizon's return window, "
             "so a 1Y test window has only about two independent outcomes per stock. CIs account for this with "
             "date-block bootstrap, but long-horizon results rest on few independent market periods.")
    L.append("- **One market regime per test window:** a 2-year test window is one market regime. A model that "
             "says BUY in a bull market looks precise there and may not elsewhere.")
    L.append("- **Not modelled:** news and fundamentals (no point-in-time history), slippage, taxes, dividends "
             f"beyond Yahoo's adjustment. The {cfg['cost']:.1%} hurdle stands in for round-trip costs.")
    L.append("- **Not investment advice.** Past performance does not guarantee future results.")
    return "\n".join(L) + "\n"
