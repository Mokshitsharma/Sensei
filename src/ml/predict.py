# src/ml/predict.py

from typing import Dict
import numpy as np
import pandas as pd

from src.ml.model import load_model, predict, predict_proba
from src.utils.config import FEATURE_COLUMNS


def predict_next_week(
    df: pd.DataFrame,
    company: str,
    model_name: str = "ml_return_model",
    task: str = "regression",
) -> Dict[str, float]:
    """
    Predict next-week price movement using classical ML.
    If model not found, return neutral prediction.
    """

    try:
        model = load_model(model_name)
    except Exception:
        return {
            "prediction": 0.0,
            "direction": "NEUTRAL",
            "confidence": 0.0,
            "prob_up": 0.5,
        }

    # Must match the exact 9-column schema the model was trained on
    # (src/utils/config.py FEATURE_COLUMNS) — not "every other column",
    # which previously leaked in raw OHLCV/volume and broke SHAP (which
    # already explains the model against this same canonical list).
    feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]

    latest_X = df[feature_cols].iloc[-1:].values
    y_pred = predict(model, latest_X)[0]

    prob_up = 0.5
    if task == "classification":
        prob = predict_proba(model, latest_X)[0]
        confidence = prob * 100
        direction = "UP" if prob >= 0.5 else "DOWN"
        prediction = prob
        prob_up = float(prob)
    else:
        direction = "UP" if y_pred > 0 else "DOWN"
        confidence = min(abs(y_pred) * 100, 100)
        prediction = y_pred
        prob_up = tree_vote_prob_up(model, latest_X)

    return {
        "prediction": float(prediction),
        "direction": direction,
        "confidence": round(float(confidence), 2),
        "prob_up": prob_up,
    }


def tree_vote_prob_up(model, X) -> float:
    """Fraction of an ensemble regressor's trees that predict a positive
    return for the single row X. Falls back to 1/0 on the sign of the
    prediction for models without `estimators_`."""
    trees = getattr(model, "estimators_", None)
    if trees is None:
        return 1.0 if float(model.predict(X)[0]) > 0 else 0.0
    trees = list(trees.ravel()) if hasattr(trees, "ravel") else list(trees)
    votes = [float(t.predict(X)[0]) > 0 for t in trees]
    return float(np.mean(votes)) if votes else 0.5
