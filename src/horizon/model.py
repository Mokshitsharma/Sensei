"""One horizon's models: a LightGBM classifier for P(return > cost) and three
LightGBM quantile regressors (10/50/90%) for the log return.

Saved as LightGBM's plain-text model format (gzipped) plus JSON — no
pickle, so a loaded model file cannot execute code.
"""

from __future__ import annotations

import gzip
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.horizon.features import CATEGORICAL, FEATURES

QUANTILES = (0.1, 0.5, 0.9)

BASE_PARAMS = dict(
    learning_rate=0.03, num_leaves=15, min_child_samples=300, subsample=0.7, subsample_freq=1,
    colsample_bytree=0.7, reg_lambda=1.0, verbose=-1, n_jobs=max(1, (os.cpu_count() or 2) - 1), random_state=42,
    deterministic=True, force_row_wise=True,
)
N_TREES_CLF = 300
N_TREES_Q = 200


def log_cost(cost: float) -> float:
    return float(np.log1p(cost))


@dataclass
class SeqContext:
    """Full-panel numeric features (rows aligned with the panel's RangeIndex,
    p_calm filled for the current regime fit) and each row's lookback window.
    Needed only by the TCN classifier."""
    numeric: np.ndarray
    seq_idx: np.ndarray


@dataclass
class HorizonModel:
    horizon: int
    cost: float
    kind: str = "lgbm"  # classifier: "lgbm" or "tcn"; quantiles are always LightGBM
    clf: lgb.Booster | None = None
    tcn: object | None = None
    quantiles: dict[float, lgb.Booster] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    onnx: dict = field(default_factory=dict)  # name -> onnxruntime session (live inference)
    source_dir: Path | None = None

    def fit(self, train: pd.DataFrame, seq: SeqContext | None = None) -> "HorizonModel":
        X = train[FEATURES]
        y_ret = train[f"fwd_{self.horizon}"].to_numpy()
        y_cls = (y_ret > log_cost(self.cost)).astype(int)
        if self.kind == "tcn":
            from src.horizon.deep import Scaler, TCNClassifier

            rows = train.index.to_numpy()
            scaler = Scaler.fit(seq.numeric[rows])
            self.tcn = TCNClassifier(scaler).fit(scaler(seq.numeric[seq.seq_idx[rows]]), y_cls)
        else:
            clf = lgb.LGBMClassifier(objective="binary", n_estimators=N_TREES_CLF, **BASE_PARAMS)
            clf.fit(X, y_cls, categorical_feature=CATEGORICAL)
            self.clf = clf.booster_
        for q in QUANTILES:
            reg = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=N_TREES_Q, **BASE_PARAMS)
            reg.fit(X, y_ret, categorical_feature=CATEGORICAL)
            self.quantiles[q] = reg.booster_
        self.meta = {
            "horizon": self.horizon, "cost": self.cost, "kind": self.kind, "train_rows": int(len(train)),
            "train_max_date": str(pd.Timestamp(train["date"].max()).date()),
            "train_max_target_end": str(pd.Timestamp(train[f"end_{self.horizon}"].max()).date()),
            "train_base_rate": float(y_cls.mean()),
        }
        return self

    def predict(self, X: pd.DataFrame, seq: SeqContext | None = None) -> pd.DataFrame:
        X = X[FEATURES]
        out = pd.DataFrame(index=X.index)
        xf = X.to_numpy(np.float32) if self.onnx else None
        if self.kind == "tcn":
            rows = X.index.to_numpy()
            out["p_raw"] = self.tcn.predict(self.tcn.scaler(seq.numeric[seq.seq_idx[rows]]))
        elif self.onnx:
            out["p_raw"] = self.onnx["clf"].run(None, {"x": xf})[1][:, 1]
        else:
            out["p_raw"] = self.clf.predict(X)
        if self.onnx:
            qs = np.column_stack([self.onnx[f"q{int(q * 100)}"].run(None, {"x": xf})[0].ravel() for q in QUANTILES])
        else:
            qs = np.column_stack([self.quantiles[q].predict(X) for q in QUANTILES])
        qs.sort(axis=1)  # quantile regressors are fitted separately and can cross
        out["q10"], out["q50"], out["q90"] = qs[:, 0], qs[:, 1], qs[:, 2]
        return out

    # ---- persistence -------------------------------------------------------
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        if self.kind == "tcn":
            self.tcn.save(d, self.horizon)
        else:
            _save(self.clf, d / f"h{self.horizon}_clf.txt.gz")
        for q, b in self.quantiles.items():
            _save(b, d / f"h{self.horizon}_q{int(q * 100)}.txt.gz")
        (d / f"h{self.horizon}_meta.json").write_text(json.dumps(self.meta, indent=2))
        boosters = ({} if self.kind == "tcn" else {"clf": self.clf}) |             {f"q{int(q * 100)}": b for q, b in self.quantiles.items()}
        for name, b in boosters.items():
            data = to_onnx(b)
            if data is not None:
                (d / f"h{self.horizon}_{name}.onnx.gz").write_bytes(gzip.compress(data))

    @classmethod
    def load(cls, directory: str | Path, horizon: int,
             runtime: str = os.environ.get("SENSEI_LGBM_RUNTIME", "onnx")) -> "HorizonModel":
        d = Path(directory)
        meta = json.loads((d / f"h{horizon}_meta.json").read_text())
        m = cls(horizon=horizon, cost=meta["cost"], kind=meta.get("kind", "lgbm"), meta=meta)
        m.source_dir = d
        if m.kind == "tcn":
            from src.horizon.deep import TCNClassifier
            m.tcn = TCNClassifier.load(d, horizon)
        names = ([] if m.kind == "tcn" else ["clf"]) + [f"q{int(q * 100)}" for q in QUANTILES]
        files = {n: d / f"h{horizon}_{n}.onnx.gz" for n in names}
        if runtime == "onnx" and all(f.exists() for f in files.values()) and _ort() is not None:
            m.onnx = {n: _session(gzip.decompress(f.read_bytes())) for n, f in files.items()}
            return m  # native boosters load lazily (native_clf) only when needed, e.g. for SHAP
        if m.kind != "tcn":
            m.clf = _load(d / f"h{horizon}_clf.txt.gz")
        m.quantiles = {q: _load(d / f"h{horizon}_q{int(q * 100)}.txt.gz") for q in QUANTILES}
        return m

    def native_clf(self) -> lgb.Booster | None:
        if self.clf is None and self.kind != "tcn" and self.source_dir is not None:
            self.clf = _load(self.source_dir / f"h{self.horizon}_clf.txt.gz")
        return self.clf


def _save(booster: lgb.Booster, path: Path) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(booster.model_to_string())


def _load(path: Path) -> lgb.Booster:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return lgb.Booster(model_str=f.read())


def _ort():
    try:
        import onnxruntime
        return onnxruntime
    except ImportError:
        return None


def _session(data: bytes):
    ort = _ort()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])


def to_onnx(booster: lgb.Booster) -> bytes | None:
    """LightGBM -> ONNX (onnxmltools). None when the converter is not
    installed (training machines have it; the API only needs onnxruntime)."""
    try:
        import onnxmltools
        from onnxmltools.convert.common.data_types import FloatTensorType
    except ImportError:
        return None
    onx = onnxmltools.convert_lightgbm(booster, initial_types=[("x", FloatTensorType([None, len(FEATURES)]))],
                                       target_opset=15, zipmap=False)
    return onx.SerializeToString()
