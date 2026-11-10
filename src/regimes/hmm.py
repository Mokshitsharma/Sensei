# src/regimes/hmm.py

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM


class MarketRegimeHMM:
    """
    Hidden Markov Model for detecting market regimes.
    """

    def __init__(self, n_components=2):
        self.model = GaussianHMM(
            n_components=n_components,
            covariance_type="diag",   # ← IMPORTANT FIX
            n_iter=200,
            random_state=42,
        )
        self.fitted = False

    # =====================================================
    # FIT MODEL
    # =====================================================
    def fit(self, df: pd.DataFrame):

        if df is None or len(df) < 30:
            raise ValueError("Not enough data to fit HMM")

        # ------------------------------------------
        # Use returns ONLY (stationary series)
        # ------------------------------------------
        if "close" in df.columns:
            returns = df["close"].pct_change()
        elif "Close" in df.columns:
            returns = df["Close"].pct_change()
        else:
            raise ValueError("No close column found for HMM")

        returns = returns.dropna()

        # Remove extreme outliers (stability)
        returns = returns[abs(returns) < 0.5]

        if len(returns) < 20:
            raise ValueError("Insufficient clean return samples for HMM")

        X = returns.values.reshape(-1, 1)

        # Add tiny noise to prevent singular covariance
        X = X + 1e-6 * np.random.randn(*X.shape)

        self.model.fit(X)
        self.fitted = True

    # =====================================================
    # PREDICT REGIME
    # =====================================================
    def predict(self, df: pd.DataFrame):

        if not self.fitted:
            raise ValueError("HMM model not fitted")

        if "close" in df.columns:
            returns = df["close"].pct_change()
        elif "Close" in df.columns:
            returns = df["Close"].pct_change()
        else:
            raise ValueError("No close column found for HMM")

        returns = returns.dropna()
        returns = returns[abs(returns) < 0.5]

        X = returns.values.reshape(-1, 1)

        states = self.model.predict(X)

        # Assume higher mean return state = BULL
        means = self.model.means_.flatten()

        bull_state = np.argmax(means)
        current_state = states[-1]

        if current_state == bull_state:
            return "BULL"
        else:
            return "BEAR"

    # =====================================================
    # PREDICT REGIME SERIES
    # =====================================================
    def predict_series(self, df: pd.DataFrame) -> pd.Series:
        """Regime label for every row that has a return, indexed like df.
        Uses Viterbi over the whole input, so only pass data up to the
        date you are labelling (it looks ahead within its input)."""
        if not self.fitted:
            raise ValueError("HMM model not fitted")
        col = "close" if "close" in df.columns else "Close"
        returns = df[col].pct_change().dropna()
        returns = returns[abs(returns) < 0.5]
        states = self.model.predict(returns.values.reshape(-1, 1))
        bull_state = int(np.argmax(self.model.means_.flatten()))
        labels = np.where(states == bull_state, "BULL", "BEAR")
        return pd.Series(labels, index=returns.index, name="regime")
