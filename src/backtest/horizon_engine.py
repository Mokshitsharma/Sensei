"""Leak-free multi-horizon walk-forward backtest.

For one horizon h:

1. Refit dates R_0 < R_1 < ... every `refit_every` trading days. At R_i the
   models (LightGBM classifier + quantile regressors) and the market-regime
   HMM are fitted using only rows whose label resolved on or before R_i
   (end_h <= R_i, an h-day embargo) and index returns dated <= R_i.
2. The model fitted at R_i predicts every trading day in [R_i, R_{i+1}),
   using features computed from bars dated <= that day. Each refit's
   training bounds are recorded and asserted (`Fold`).
3. Periods (time-ordered, per horizon), on days whose label is known:
     test        = the last `test_days` trading days of label-known cutoffs
     validation  = the `val_days` before that, ending h days before the test
                   starts, so every validation label is known before the
                   first test cutoff
   Calibration (isotonic) and the BUY/SELL thresholds are fitted on
   validation only, then applied unchanged to test. When there is not
   enough history for both (5Y), the horizon runs in "validation_only"
   mode: calibration and thresholds are fitted on all label-known days and
   the numbers are in-sample for that tuning, labelled as such.
4. Metrics are computed on cutoffs every `cutoff_every` trading days.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from src.horizon.features import HORIZONS
from src.horizon.model import HorizonModel, SeqContext
from src.horizon.regime import RegimeParams, calm_probability, fit_regime
from src.horizon.signal import Calibrator, SignalRule, tune_rule


@dataclass
class EngineConfig:
    horizons: list[int] = field(default_factory=lambda: list(HORIZONS))
    cost: float = 0.005            # BUY is correct if the h-day return beats +0.5%
    cutoff_every: int = 10         # metric cutoffs: every 2 weeks
    refit_every: int = 63          # retrain every ~3 months
    train_stride: int = 5          # use every 5th day as a training row (labels overlap anyway)
    min_train_rows: int = 3000
    test_days: int = 504           # ~2 years
    val_days: int = 756            # ~3 years
    min_val_days: int = 252
    target_precision: float = 0.80
    min_coverage: float = 0.05
    tcn_horizons: list[int] = field(default_factory=list)  # classifier = TCN for these (validation ablation)


@dataclass(frozen=True)
class Fold:
    horizon: int
    refit_date: str
    predict_until: str
    train_rows: int
    train_max_date: str
    train_max_target_end: str
    regime_fit_end: str


class RegimeCache:
    """HMM fits keyed by refit date; shared across horizons."""

    def __init__(self, index_returns: pd.Series):
        self.returns = index_returns
        self._params: dict[pd.Timestamp, RegimeParams] = {}
        self._probs: dict[pd.Timestamp, pd.Series] = {}

    def probs(self, cutoff: pd.Timestamp) -> tuple[RegimeParams, pd.Series]:
        if cutoff not in self._params:
            p = fit_regime(self.returns, cutoff)
            self._params[cutoff] = p
            self._probs[cutoff] = calm_probability(p, self.returns)  # causal, row t uses returns <= t
        return self._params[cutoff], self._probs[cutoff]


def first_refit_position(panel: pd.DataFrame, pos: pd.Series, h: int, cfg: EngineConfig,
                         calendar: pd.DatetimeIndex) -> int:
    cand = panel[f"end_{h}"].dropna().sort_values()
    if len(cand) < cfg.min_train_rows * cfg.train_stride:
        raise ValueError(f"h={h}: not enough labelled rows")
    # date by which min_train_rows (after striding) have resolved labels
    end_date = cand.iloc[cfg.min_train_rows * cfg.train_stride - 1]
    start = int(calendar.searchsorted(end_date))
    return max(start, int(pos.min()) + 1)


def walk_forward(panel: pd.DataFrame, calendar: pd.DatetimeIndex, regimes: RegimeCache,
                 h: int, cfg: EngineConfig, log=print) -> tuple[pd.DataFrame, list[Fold]]:
    pos = pd.Series(calendar.searchsorted(panel["date"]), index=panel.index)
    if not (calendar[pos.to_numpy()] == panel["date"].to_numpy()).all():
        raise ValueError("panel dates must lie on the trading calendar")
    end = panel[f"end_{h}"]
    trainable = end.notna() & (pos % cfg.train_stride == 0)

    kind = "tcn" if h in cfg.tcn_horizons else "lgbm"
    if kind == "tcn":
        from src.horizon.deep import NUM, sequence_index
        if not isinstance(panel.index, pd.RangeIndex) or panel.index.start != 0:
            raise ValueError("TCN needs a panel with a RangeIndex sorted by (ticker, date)")
        seq_idx = sequence_index(panel)
        base_num = panel[NUM[:-1]].to_numpy(dtype=np.float32)
    r0 = first_refit_position(panel, pos, h, cfg, calendar)
    last = int(pos.max())
    refits = list(range(r0, last + 1, cfg.refit_every))
    out, folds = [], []
    for i, rp in enumerate(refits):
        R = calendar[rp]
        nxt = refits[i + 1] if i + 1 < len(refits) else last + 1
        params, p_calm = regimes.probs(R)
        train_mask = trainable & (end <= R)
        train = panel.loc[train_mask].copy()
        train["p_calm"] = train["date"].map(p_calm).astype("float32")
        seq = None
        if kind == "tcn":  # lookback windows only reach earlier rows of the same ticker
            seq = SeqContext(np.column_stack([base_num, panel["date"].map(p_calm).to_numpy(np.float32)]), seq_idx)
        model = HorizonModel(horizon=h, cost=cfg.cost, kind=kind).fit(train, seq)

        fold = Fold(h, str(R.date()), str(calendar[nxt - 1].date()), int(len(train)),
                    model.meta["train_max_date"], model.meta["train_max_target_end"], params.fit_end)
        # Hard guard: nothing used for this fit is dated after R.
        assert pd.Timestamp(fold.train_max_target_end) <= R, fold
        assert pd.Timestamp(fold.train_max_date) <= R, fold
        assert pd.Timestamp(fold.regime_fit_end) <= R, fold
        folds.append(fold)

        test_mask = (pos >= rp) & (pos < nxt)
        test = panel.loc[test_mask].copy()
        test["p_calm"] = test["date"].map(p_calm).astype("float32")
        pred = model.predict(test, seq)
        keep = test[["ticker", "date", "close", "sma_cross_up", "idx_ret_63", "p_calm",
                     f"fwd_{h}", f"end_{h}"]].rename(columns={f"fwd_{h}": "fwd", f"end_{h}": "end"})
        keep = pd.concat([keep, pred], axis=1)
        keep["refit_date"] = R
        out.append(keep)
        del seq
        if i % 8 == 0 or i == len(refits) - 1:
            log(f"  h={h} refit {i + 1}/{len(refits)} {R.date()} train={len(train)}")
    preds = pd.concat(out, ignore_index=True)
    preds.insert(2, "horizon", h)
    preds["pos"] = calendar.searchsorted(preds["date"])
    return preds, folds


@dataclass
class PeriodSplit:
    horizon: int
    mode: str  # "held_out_test" | "validation_only"
    first_pred: str
    val_start: str
    val_end: str
    test_start: str | None
    test_end: str | None
    last_label_known: str


def assign_periods(preds: pd.DataFrame, calendar: pd.DatetimeIndex, h: int,
                   cfg: EngineConfig) -> tuple[pd.DataFrame, PeriodSplit]:
    preds = preds.copy()
    first = int(preds["pos"].min())
    preds["is_cutoff"] = (preds["pos"] - first) % cfg.cutoff_every == 0
    known = preds["fwd"].notna()
    last_known = int(preds.loc[known, "pos"].max())
    test_start = last_known - cfg.test_days + 1
    val_end = test_start - h - 1
    val_start = max(first, val_end - cfg.val_days + 1)
    preds["period"] = "unresolved"
    if val_end - val_start + 1 >= cfg.min_val_days:
        mode = "held_out_test"
        preds.loc[known & (preds["pos"] >= val_start) & (preds["pos"] <= val_end), "period"] = "validation"
        preds.loc[known & (preds["pos"] >= test_start), "period"] = "test"
        preds.loc[known & (preds["pos"] < val_start), "period"] = "pre_validation"
        preds.loc[known & (preds["pos"] > val_end) & (preds["pos"] < test_start), "period"] = "embargo"
        split = PeriodSplit(h, mode, str(calendar[first].date()), str(calendar[val_start].date()),
                            str(calendar[val_end].date()), str(calendar[test_start].date()),
                            str(calendar[last_known].date()), str(calendar[last_known].date()))
    else:
        mode = "validation_only"
        preds.loc[known, "period"] = "validation"
        split = PeriodSplit(h, mode, str(calendar[first].date()), str(calendar[first].date()),
                            str(calendar[last_known].date()), None, None, str(calendar[last_known].date()))
    return preds, split


def calibrate_and_tune(preds: pd.DataFrame, h: int, cfg: EngineConfig) -> tuple[pd.DataFrame, Calibrator, SignalRule]:
    val = preds[preds["period"] == "validation"]
    lc = np.log1p(cfg.cost)
    cal = Calibrator.fit(val["p_raw"].to_numpy(), (val["fwd"] > lc).to_numpy())
    preds = preds.copy()
    preds["p_cal"] = cal(preds["p_raw"])
    v = preds[preds["period"] == "validation"]
    rule = tune_rule(h, v["p_cal"].to_numpy(), v["fwd"].to_numpy(), v["p_calm"].to_numpy(),
                     v["idx_ret_63"].to_numpy(), cfg.cost, cfg.target_precision, cfg.min_coverage)
    preds["signal"] = rule.decide(preds["p_cal"], preds["p_calm"], preds["idx_ret_63"])
    preds["pred_price"] = preds["close"] * np.exp(preds["q50"])
    preds["price_lo"] = preds["close"] * np.exp(preds["q10"])
    preds["price_hi"] = preds["close"] * np.exp(preds["q90"])
    preds["actual_price"] = preds["close"] * np.exp(preds["fwd"])
    return preds, cal, rule


def folds_to_records(folds: list[Fold]) -> list[dict]:
    return [asdict(f) for f in folds]


def replay(preds: pd.DataFrame, ticker: str, date: str) -> pd.DataFrame:
    """Single-date replay: every horizon's prediction made on `date` (or the
    last trading day before it) for `ticker`, next to what happened."""
    d = pd.Timestamp(date)
    p = preds[(preds["ticker"] == ticker) & (preds["date"] <= d)]
    if p.empty:
        return p
    day = p["date"].max()
    p = p[p["date"] == day].sort_values("horizon")
    cols = ["ticker", "date", "horizon", "period", "close", "p_cal", "signal", "price_lo",
            "pred_price", "price_hi", "end", "actual_price", "fwd", "refit_date"]
    out = p[[c for c in cols if c in p]].copy()
    out["resolved"] = out["fwd"].notna()
    inside = (out["actual_price"] >= out["price_lo"]) & (out["actual_price"] <= out["price_hi"])
    out["inside_band"] = np.where(out["resolved"], inside, None)
    return out.reset_index(drop=True)
