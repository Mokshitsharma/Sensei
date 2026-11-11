"""Does a deep sequence model beat LightGBM? Validation-window ablation.

For each horizon given, one time-ordered split identical to the backtest's
validation window (src/backtest/horizon_engine.py):
  train: rows whose label resolved before the validation window starts
  eval:  validation-window rows (the test window is never touched)
Models, all predicting P(h-day return > cost):
  - LightGBM (src/horizon/model.py settings)
  - LSTM and a small temporal CNN over the last 30 days of the same features
    (scaler fitted on the training rows only)
Metric: ROC AUC and log loss on the validation rows, deep models over
several seeds. A deep model is kept only if it beats LightGBM on both
metrics on average AND its worst seed still beats LightGBM's AUC.

    python scripts/ablation_deep.py --horizons 21,252 --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import paths  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import log_loss, roc_auc_score  # noqa: E402

from src.backtest.horizon_engine import EngineConfig, RegimeCache  # noqa: E402
from src.data.clean import clean_prices, trading_calendar  # noqa: E402
from src.data.nifty50 import INDEX_TICKER, backtest_universe  # noqa: E402
from src.etl.store import DEFAULT_PARQUET_PATH, read_prices_parquet  # noqa: E402
from src.horizon.features import INDEX_FEATURES, STOCK_FEATURES, build_panel  # noqa: E402
from src.horizon.model import HorizonModel  # noqa: E402
from src.horizon.regime import index_log_returns  # noqa: E402

SEQ = 30
NUM = STOCK_FEATURES + INDEX_FEATURES + ["p_calm"]


class LSTMClf(torch.nn.Module):
    def __init__(self, f):
        super().__init__()
        self.rnn = torch.nn.LSTM(f, 32, batch_first=True)
        self.out = torch.nn.Linear(32, 1)

    def forward(self, x):
        _, (h, _) = self.rnn(x)
        return self.out(h[-1]).squeeze(-1)


class TCNClf(torch.nn.Module):
    def __init__(self, f):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv1d(f, 32, 3, padding=2, dilation=1), torch.nn.ReLU(),
            torch.nn.Conv1d(32, 32, 3, padding=4, dilation=2), torch.nn.ReLU(),
            torch.nn.Conv1d(32, 32, 3, padding=8, dilation=4), torch.nn.ReLU())
        self.out = torch.nn.Linear(32, 1)

    def forward(self, x):
        z = self.net(x.transpose(1, 2))
        return self.out(z[:, :, -1]).squeeze(-1)


def sequences(panel: pd.DataFrame, rows: np.ndarray, mu, sd) -> np.ndarray:
    """X[i] = standardised features of the SEQ days ending at row i (same ticker)."""
    feats = ((panel[NUM].to_numpy(np.float32) - mu) / sd)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    tick = panel["ticker"].to_numpy()
    X = np.zeros((len(rows), SEQ, len(NUM)), np.float32)
    for k, i in enumerate(rows):
        lo = i - SEQ + 1
        while tick[lo] != tick[i]:
            lo += 1
        seg = feats[lo: i + 1]
        X[k, SEQ - len(seg):] = seg
    return X


def train_torch(model, X, y, epochs=6, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = torch.nn.BCEWithLogitsLoss()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))
    n = len(X)
    for _ in range(epochs):
        # time order is kept for evaluation; minibatch order within the
        # training set does not leak anything (all training labels precede eval)
        perm = torch.randperm(n)
        model.train()
        for b in range(0, n, 256):
            ix = perm[b: b + 256]
            opt.zero_grad()
            loss = lossf(model(Xt[ix]), yt[ix])
            loss.backward()
            opt.step()
    return model


def predict_torch(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(torch.cat([model(torch.from_numpy(X[b: b + 2048])) for b in range(0, len(X), 2048)])).numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="21,252")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", default=str(paths.results_dir("horizon") / "ablation_deep.json"))
    args = ap.parse_args()
    torch.set_num_threads(4)
    cfg = EngineConfig()
    bars, _ = clean_prices(read_prices_parquet(paths.prices_parquet(), tickers=backtest_universe() + [INDEX_TICKER]))
    cal = trading_calendar(bars)
    panel = build_panel(bars).sort_values(["ticker", "date"]).reset_index(drop=True)
    rc = RegimeCache(index_log_returns(bars[bars.ticker == INDEX_TICKER].set_index("date")["close"]))
    pos = cal.searchsorted(panel["date"])
    results = {}
    for h in [int(x) for x in args.horizons.split(",")]:
        t0 = time.time()
        known = panel[f"fwd_{h}"].notna().to_numpy()
        last_known = int(pos[known].max())
        test_start = last_known - cfg.test_days + 1
        val_end = test_start - h - 1
        val_start = val_end - cfg.val_days + 1
        V0 = cal[val_start]
        _, p_calm = rc.probs(V0)
        panel["p_calm"] = panel["date"].map(p_calm).astype("float32")
        lc = np.log1p(cfg.cost)
        tr = np.where(known & (panel[f"end_{h}"] <= V0).to_numpy() & (pos % cfg.train_stride == 0))[0]
        ev = np.where(known & (pos >= val_start) & (pos <= val_end))[0]
        ytr = (panel[f"fwd_{h}"].to_numpy()[tr] > lc).astype(int)
        yev = (panel[f"fwd_{h}"].to_numpy()[ev] > lc).astype(int)

        gbm = HorizonModel(horizon=h, cost=cfg.cost).fit(panel.iloc[tr])
        p_gbm = gbm.predict(panel.iloc[ev])["p_raw"].to_numpy()

        mu = np.nanmean(panel[NUM].to_numpy(np.float32)[tr], axis=0)
        sd = np.nanstd(panel[NUM].to_numpy(np.float32)[tr], axis=0) + 1e-6
        Xtr, Xev = sequences(panel, tr, mu, sd), sequences(panel, ev, mu, sd)
        res = {"val_start": str(V0.date()), "val_end": str(cal[val_end].date()),
               "train_rows": int(len(tr)), "eval_rows": int(len(ev)), "eval_base_rate": float(yev.mean())}
        def score(p):
            p = np.clip(p, 1e-6, 1 - 1e-6)
            return {"auc": float(roc_auc_score(yev, p)), "log_loss": float(log_loss(yev, p))}

        res["lightgbm"] = score(p_gbm)
        seeds = [int(s) for s in args.seeds.split(",")]
        for name, cls in (("lstm", LSTMClf), ("tcn", TCNClf)):
            ts = time.time()
            runs = []
            for seed in seeds:
                torch.manual_seed(seed)
                m = train_torch(cls(len(NUM)), Xtr, ytr, seed=seed)
                runs.append(score(predict_torch(m, Xev)))
            res[name] = {"auc_mean": float(np.mean([r["auc"] for r in runs])),
                         "auc_min": float(np.min([r["auc"] for r in runs])),
                         "log_loss_mean": float(np.mean([r["log_loss"] for r in runs])),
                         "seeds": runs}
            res[f"{name}_train_seconds"] = round(time.time() - ts, 1)
        best = res["lightgbm"]
        res["keep_deep"] = [n for n in ("lstm", "tcn")
                            if res[n]["auc_mean"] > best["auc"] and res[n]["log_loss_mean"] < best["log_loss"]
                            and res[n]["auc_min"] > best["auc"]]
        res["seconds"] = round(time.time() - t0, 1)
        results[str(h)] = res
        print(h, json.dumps({k: v for k, v in res.items()}, indent=None))
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
