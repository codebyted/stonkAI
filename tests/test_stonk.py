import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from stonkAI import (
    add_indicators,
    build_training_frame,
    feature_columns,
    normalize_columns,
    recursive_forecast,
)


def prices(n=200, slope=1.0):
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = 100 + slope * np.arange(n, dtype=float) + np.sin(np.arange(n)) * 2
    return pd.DataFrame({
        "date": dates, "open": close, "high": close + 1, "low": close - 1,
        "close": close, "volume": 1_000_000,
    })


def test_normalize_columns_flattens_yfinance_multiindex():
    cols = pd.MultiIndex.from_tuples([("Date", ""), ("Close", "AAPL"), ("Adj Close", "AAPL")])
    df = pd.DataFrame([[pd.Timestamp("2024-01-02"), 1.0, 1.0]], columns=cols)

    out = normalize_columns(df, "AAPL")

    assert list(out.columns) == ["date", "close", "adj close"]


def test_indicators_are_not_backfilled_with_future_values():
    out = add_indicators(prices())

    assert out["ma20"].iloc[:19].isna().all()
    assert out["ma5"].iloc[4] == out["close"].iloc[:5].mean()
    assert out["rsi"].dropna().between(0, 100).all()


def test_target_is_the_next_return():
    df = add_indicators(prices())
    frame = build_training_frame(df, feature_columns(df))

    expected = frame["next_close"] / frame["close"] - 1
    assert np.allclose(frame["target_return"], expected)
    assert (frame["next_close"].iloc[:-1].to_numpy() == frame["close"].iloc[1:].to_numpy()).all()


def test_recursive_forecast_continues_an_uptrend():
    df = add_indicators(prices())
    features = feature_columns(df)
    frame = build_training_frame(df, features)
    model = RandomForestRegressor(n_estimators=50, random_state=0).fit(
        frame[features], frame["target_return"]
    )

    forecast = recursive_forecast(df, model, features, "date", periods=10, use_indicators=True)

    assert len(forecast) == 10
    assert forecast["date"].min() > df["date"].max()
    assert (forecast["date"].dt.day_of_week < 5).all()
    assert forecast["predicted_close"].iloc[-1] > df["close"].iloc[-1]
