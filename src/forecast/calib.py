"""Probability calibration and its scores (fitted inside each CV fold only).

fit(): isotonic regression when the calibration rows hold at least MIN_CLASS positives and
negatives, else Platt (logistic on the logit of the raw score).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_CLASS = 200
EPS = 1e-6


@dataclass
class Calibrator:
    kind: str
    model: object

    def predict(self, s) -> np.ndarray:
        s = np.asarray(s, float)
        if self.kind == "isotonic":
            return np.clip(self.model.predict(s), EPS, 1 - EPS)
        z = np.log(np.clip(s, EPS, 1 - EPS) / (1 - np.clip(s, EPS, 1 - EPS)))
        return self.model.predict_proba(z.reshape(-1, 1))[:, 1]


def to_dict(c: Calibrator) -> dict:
    """Plain-JSON form (no pickle): isotonic knots or Platt coefficients."""
    if c.kind == "isotonic":
        return {"kind": "isotonic", "x": c.model.X_thresholds_.tolist(), "y": c.model.y_thresholds_.tolist()}
    return {"kind": "platt", "coef": float(c.model.coef_[0][0]), "intercept": float(c.model.intercept_[0])}


class _Knots:
    def __init__(self, x, y):
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)

    def predict(self, s):
        return np.interp(np.asarray(s, float), self.x, self.y)  # = sklearn isotonic with out_of_bounds="clip"


class _Platt:
    def __init__(self, a, b):
        self.a, self.b = a, b

    def predict_proba(self, z):
        p = 1 / (1 + np.exp(-(self.a * np.asarray(z, float).ravel() + self.b)))
        return np.column_stack([1 - p, p])


def from_dict(d: dict) -> Calibrator:
    if d["kind"] == "isotonic":
        return Calibrator("isotonic", _Knots(d["x"], d["y"]))
    return Calibrator("platt", _Platt(d["coef"], d["intercept"]))


def fit(s, y) -> Calibrator:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    s, y = np.asarray(s, float), np.asarray(y, float)
    pos = int(y.sum())
    if min(pos, len(y) - pos) >= MIN_CLASS:
        m = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(s, y)
        return Calibrator("isotonic", m)
    z = np.log(np.clip(s, EPS, 1 - EPS) / (1 - np.clip(s, EPS, 1 - EPS)))
    return Calibrator("platt", LogisticRegression(C=1.0).fit(z.reshape(-1, 1), y))


def brier(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def reliability(p, y, bins: int = 10) -> list[dict]:
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.any():
            out.append({"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int(m.sum()),
                        "mean_p": float(p[m].mean()), "hit_rate": float(y[m].mean())})
    return out


def ece(p, y, bins: int = 10) -> float:
    """Expected calibration error, 10 equal-width bins, weighted by bin size."""
    n = len(p)
    return float(sum(r["n"] / n * abs(r["mean_p"] - r["hit_rate"]) for r in reliability(p, y, bins)))
