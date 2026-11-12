"""Binary classifiers behind one interface: fit(kind, X, y) -> model with
.predict(X) -> P(y = 1).

kinds
  lgbm     LightGBM (the v1 model)
  xgb      XGBoost, hist
  cat      CatBoost
  ens      mean of lgbm, xgb and cat probabilities
  de       DoubleEnsemble-lite (Zhang et al. 2020, Qlib): K LightGBM
           sub-models, each on a random 80% of features, and each later
           sub-model trained with sample weights from the current
           ensemble's per-sample loss (5 loss bins; very easy and very hard
           rows are down-weighted, the middle up-weighted)
"""

from __future__ import annotations

import os

import lightgbm as lgb
import numpy as np
import pandas as pd

THREADS = max(1, (os.cpu_count() or 2) - 1)
CAT_COLS = ["sector"]

LGBM = dict(objective="binary", learning_rate=0.03, n_estimators=300, num_leaves=7, min_child_samples=2000,
            feature_fraction=0.78, bagging_fraction=0.6, bagging_freq=1, lambda_l2=0.18, lambda_l1=0.065,
            verbose=-1, seed=42, deterministic=True, force_row_wise=True)


class _Lgbm:
    def __init__(self, params: dict, feats: list[str]):
        self.p, self.feats, self.b = dict(params), feats, None

    def fit(self, X: pd.DataFrame, y: np.ndarray, w: np.ndarray | None = None):
        p = {k: v for k, v in self.p.items() if k != "n_estimators"} | {"num_threads": THREADS}
        ds = lgb.Dataset(X[self.feats], y, weight=w, categorical_feature=[c for c in CAT_COLS if c in self.feats])
        self.b = lgb.train(p, ds, num_boost_round=int(self.p.get("n_estimators", 300)))
        return self

    def predict(self, X):
        return self.b.predict(X[self.feats])


class _Xgb:
    def __init__(self, feats):
        self.feats, self.m = feats, None

    def fit(self, X, y, w=None):
        import xgboost as xgb
        self.m = xgb.XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.03, subsample=0.7,
                                   colsample_bytree=0.7, min_child_weight=200, reg_lambda=5.0, tree_method="hist",
                                   n_jobs=THREADS, random_state=42, verbosity=0)
        self.m.fit(X[self.feats].to_numpy(np.float32), y, sample_weight=w)
        return self

    def predict(self, X):
        return self.m.predict_proba(X[self.feats].to_numpy(np.float32))[:, 1]


class _Cat:
    def __init__(self, feats):
        self.feats, self.m = feats, None

    def _x(self, X):
        x = X[self.feats].copy()
        for c in CAT_COLS:
            if c in x:
                x[c] = x[c].fillna(-1).astype(int)
        return x

    def fit(self, X, y, w=None):
        from catboost import CatBoostClassifier
        self.m = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, l2_leaf_reg=5, min_data_in_leaf=500,
                                    thread_count=THREADS, random_seed=42, verbose=0, allow_writing_files=False,
                                    cat_features=[c for c in CAT_COLS if c in self.feats])
        self.m.fit(self._x(X), y, sample_weight=w)
        return self

    def predict(self, X):
        return self.m.predict_proba(self._x(X))[:, 1]


class _Ens:
    def __init__(self, params, feats):
        self.ms = [_Lgbm(params, feats), _Xgb(feats), _Cat(feats)]

    def fit(self, X, y, w=None):
        for m in self.ms:
            m.fit(X, y, w)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.ms], axis=0)


class _DE:
    def __init__(self, params, feats, k: int = 4, seed: int = 42):
        self.p, self.feats, self.k, self.rng = params, feats, k, np.random.default_rng(seed)
        self.ms: list[_Lgbm] = []

    def fit(self, X, y, w=None):
        y = np.asarray(y, float)
        weights = np.ones(len(y)) if w is None else np.asarray(w, float)
        pred_sum = np.zeros(len(y))
        for i in range(self.k):
            sub = [f for f in self.feats if f in CAT_COLS or self.rng.random() < 0.8]
            m = _Lgbm(self.p | {"seed": 42 + i}, sub).fit(X, y, weights)
            self.ms.append(m)
            pred_sum += m.predict(X)
            p = np.clip(pred_sum / (i + 1), 1e-6, 1 - 1e-6)
            loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
            q = pd.qcut(pd.Series(loss).rank(method="first"), 5, labels=False).to_numpy()
            weights = np.array([0.6, 1.2, 1.4, 1.0, 0.5])[q]  # easy .. hard
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.ms], axis=0)


def make(kind: str, feats: list[str], params: dict | None = None):
    p = LGBM | (params or {})
    return {"lgbm": lambda: _Lgbm(p, feats), "xgb": lambda: _Xgb(feats), "cat": lambda: _Cat(feats),
            "ens": lambda: _Ens(p, feats), "de": lambda: _DE(p, feats)}[kind]()
