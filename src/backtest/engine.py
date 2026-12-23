# src/backtest/engine.py

import numpy as np
import pandas as pd


COST = 0.0015  # per side: STT, stamp duty, exchange, SEBI, GST, DP charge, slippage (src/acc/costs.py)


def run_backtest(price_df, signals_series, initial_capital=100000, cost=COST, next_open=True):
    """
    Simple long-only backtest using BUY / SELL signals.

    LEGACY: only the old Streamlit app (app.py, "Strategy Backtest") shows it; api/compute.backtest wraps it but no
    route calls that. No published Sensei result comes from here: those use src/backtest/walkforward.py,
    src/backtest/horizon_engine.py and src/forecast/.

    A signal is known only at the close of its bar, so the order fills at the next bar's open and pays `cost` of
    its value on each buy and sell. next_open=False fills at the signal's own close, which nobody can trade; with
    cost=0 it is kept for arithmetic tests only.
    """

    df = price_df.copy()

    # ------------------------------------------
    # Handle column naming safely
    # ------------------------------------------
    if "close" in df.columns:
        close_col = "close"
    elif "Close" in df.columns:
        close_col = "Close"
    else:
        raise ValueError("No close column found in price data")
    open_col = "open" if "open" in df.columns else "Open"
    if next_open and open_col not in df.columns:
        raise ValueError("No open column found in price data")

    df["signal"] = signals_series.values

    cash = initial_capital
    position = 0
    equity_curve = []

    for i in range(len(df)):
        price = df[close_col].iloc[i]
        if next_open:  # yesterday's signal, filled at today's open
            fill = df[open_col].iloc[i]
            signal = df["signal"].iloc[i - 1] if i else "HOLD"
        else:
            fill = price
            signal = df["signal"].iloc[i]

        # BUY
        if signal == "BUY" and cash > 0:
            position = cash * (1 - cost) / fill
            cash = 0

        # SELL
        elif signal == "SELL" and position > 0:
            cash = position * fill * (1 - cost)
            position = 0

        net_worth = cash + position * price
        equity_curve.append(net_worth)

    df["equity"] = equity_curve

    return df
