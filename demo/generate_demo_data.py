#!/usr/bin/env python3
"""Generate the static live-demo snapshot (demo/data.json).

Fetches real price history with yfinance and runs the same modelling approach
as the Flask app:

- Feature engineering replicates ``clean_data`` in ``data/process_data.py``
  (price/volume change, high-low range, daily return, 20-day volatility,
  SMA 20/50, RSI-14, MACD + signal). It is replicated rather than imported
  because ``data/process_data.py`` imports SQLAlchemy at module level and the
  demo generator should stay dependency-light.
- Model is the app's model (``app/run.py``): ``StandardScaler`` +
  ``GradientBoostingRegressor(n_estimators=100, learning_rate=0.1,
  max_depth=5, random_state=42)`` predicting next close ("Tomorrow").

One deliberate difference from the app: backtest metrics here use a
*chronological* hold-out (train on the first 80% of sessions, test on the
last 20%) instead of the app's random ``train_test_split``, which leaks
future information into training for time-series data. The headline
next-close prediction comes from a model retrained on 100% of the history.

Usage:
    pip install yfinance scikit-learn pandas numpy
    python demo/generate_demo_data.py

The output is a snapshot: prices are real market data as of each ticker's
last session (``as_of``), not a live feed. Educational demo only — not
financial advice.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

TICKERS = [
    {"symbol": "AAPL", "name": "Apple", "currency": "USD", "market": "NASDAQ"},
    {"symbol": "MSFT", "name": "Microsoft", "currency": "USD", "market": "NASDAQ"},
    {"symbol": "NVDA", "name": "NVIDIA", "currency": "USD", "market": "NASDAQ"},
    {"symbol": "2222.SR", "name": "Saudi Aramco", "currency": "SAR", "market": "Tadawul"},
    {"symbol": "1120.SR", "name": "Al Rajhi Bank", "currency": "SAR", "market": "Tadawul"},
]

HISTORY_PERIOD = "2y"      # ~500 sessions: enough for SMA-50 + hold-out
CHART_SESSIONS = 180       # sessions shown in the demo chart
TEST_FRACTION = 0.2        # chronological hold-out tail
OUTPUT = Path(__file__).with_name("data.json")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Faithful replication of data/process_data.py:clean_data (see docstring)."""
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    df["Price_Change"] = df["Close"].pct_change().fillna(0)
    df["Volume_Change"] = df["Volume"].pct_change().fillna(0)
    df["High_Low_Range"] = df["High"] - df["Low"]
    df["Daily_Return"] = df["Close"].pct_change().fillna(0)
    for col in ("Price_Change", "Volume_Change", "Daily_Return"):
        df[col] = df[col].replace([np.inf, -np.inf], 0)
    df["Volatility"] = df["Daily_Return"].rolling(window=20).std().fillna(0)
    df["SMA_20"] = df["Close"].rolling(window=20).mean().bfill().fillna(df["Close"])
    df["SMA_50"] = df["Close"].rolling(window=50).mean().bfill().fillna(df["Close"])
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean().fillna(0)
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean().fillna(0)
    rs = np.where(loss != 0, gain / loss, 0)
    df["RSI"] = np.where(rs != 0, 100 - (100 / (1 + rs)), 50)
    df["RSI"] = pd.Series(df["RSI"], index=df.index).fillna(50).replace([np.inf, -np.inf], 50)
    exp1 = df["Close"].ewm(span=12, adjust=False).mean()
    exp2 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = (exp1 - exp2).fillna(0)
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean().fillna(0)
    df["Tomorrow"] = df["Close"].shift(-1)
    df["Date"] = df.index
    # NOTE: unlike the app, the last row is kept here (its Tomorrow is NaN)
    # because it is the row we predict from. Training rows drop it below.
    numeric = df.select_dtypes(include=[np.number]).columns
    df[numeric] = df[numeric].replace([np.inf, -np.inf], 0)
    df = df.fillna(0)
    for col in numeric:
        if df[col].abs().max() > 1e10:
            df[col] = df[col].clip(-1e6, 1e6)
    return df


def make_model() -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
    )


def process(meta: dict) -> dict:
    raw = yf.Ticker(meta["symbol"]).history(period=HISTORY_PERIOD)
    if raw.empty or len(raw) < 120:
        raise RuntimeError(f"not enough data for {meta['symbol']}: {len(raw)} rows")
    df = clean_data(raw)
    feature_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns if c != "Tomorrow"
    ]
    trainable = df.iloc[:-1]  # last row has no Tomorrow target
    X, y = trainable[feature_cols], trainable["Tomorrow"]

    # --- chronological hold-out backtest ---
    split = int(len(X) * (1 - TEST_FRACTION))
    scaler_bt = StandardScaler().fit(X.iloc[:split])
    model_bt = make_model().fit(scaler_bt.transform(X.iloc[:split]), y.iloc[:split])
    preds = model_bt.predict(scaler_bt.transform(X.iloc[split:]))
    actual = y.iloc[split:].to_numpy()
    prev_close = trainable["Close"].iloc[split:].to_numpy()
    errors = preds - actual
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))
    mape = float(np.mean(np.abs(errors / actual)) * 100)
    directional = float(
        np.mean(np.sign(preds - prev_close) == np.sign(actual - prev_close)) * 100
    )
    # Naive baseline: predict tomorrow = today.
    naive_mae = float(np.mean(np.abs(prev_close - actual)))

    # --- final model on all history -> next-close prediction ---
    scaler = StandardScaler().fit(X)
    model = make_model().fit(scaler.transform(X), y)
    latest = df.iloc[[-1]]
    prediction = float(model.predict(scaler.transform(latest[feature_cols]))[0])
    latest_close = float(df["Close"].iloc[-1])
    importances = sorted(
        zip(feature_cols, model.feature_importances_),
        key=lambda kv: kv[1],
        reverse=True,
    )[:6]

    chart = df.tail(CHART_SESSIONS)
    last = df.iloc[-1]
    return {
        **meta,
        "as_of": df.index[-1].strftime("%Y-%m-%d"),
        "sessions": int(len(df)),
        "latest_close": round(latest_close, 2),
        "day_change_pct": round(float(last["Daily_Return"]) * 100, 2),
        "prediction": {
            "next_close": round(prediction, 2),
            "implied_move_pct": round((prediction - latest_close) / latest_close * 100, 2),
        },
        "indicators": {
            "sma_20": round(float(last["SMA_20"]), 2),
            "sma_50": round(float(last["SMA_50"]), 2),
            "rsi_14": round(float(last["RSI"]), 1),
            "macd": round(float(last["MACD"]), 3),
            "macd_signal": round(float(last["MACD_Signal"]), 3),
            "volatility_20d_pct": round(float(last["Volatility"]) * 100, 2),
            "volume": int(last["Volume"]),
        },
        "backtest": {
            "method": "chronological hold-out: train first 80% of sessions, test last 20%",
            "test_sessions": int(len(actual)),
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "mape_pct": round(mape, 2),
            "directional_accuracy_pct": round(directional, 1),
            "naive_mae": round(naive_mae, 2),
        },
        "top_features": [
            {"feature": name, "importance_pct": round(float(imp) * 100, 1)}
            for name, imp in importances
        ],
        "history": {
            "dates": [d.strftime("%Y-%m-%d") for d in chart.index],
            "close": [round(float(v), 2) for v in chart["Close"]],
            "sma_20": [round(float(v), 2) for v in chart["SMA_20"]],
            "sma_50": [round(float(v), 2) for v in chart["SMA_50"]],
        },
    }


def main() -> None:
    tickers = []
    for meta in TICKERS:
        result = process(meta)
        tickers.append(result)
        bt = result["backtest"]
        print(
            f"{result['symbol']:8s} as_of={result['as_of']} close={result['latest_close']} "
            f"pred={result['prediction']['next_close']} "
            f"({result['prediction']['implied_move_pct']:+.2f}%) "
            f"MAE={bt['mae']} naiveMAE={bt['naive_mae']} dir={bt['directional_accuracy_pct']}%"
        )
    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "yfinance snapshot (real market data, not a live feed)",
        "model": "StandardScaler + GradientBoostingRegressor(n_estimators=100, "
                 "learning_rate=0.1, max_depth=5, random_state=42), "
                 "features as in data/process_data.py:clean_data",
        "tickers": tickers,
    }
    OUTPUT.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
