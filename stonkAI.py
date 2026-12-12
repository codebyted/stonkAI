"""
Stock Price Predictor (stonkAI)

Data: Yahoo Finance (yfinance) or your own CSV/XLSX with date and OHLCV columns.
Models: RandomForest (default) and XGBoost (optional, if installed).
Features: moving averages, RSI, daily % change, close and volume.

The model predicts the next period's return and turns it back into a price.
(Tree models cannot predict above the highest price they were trained on, so a
model trained on raw prices goes flat as soon as a stock reaches new highs.)

Shows test-set metrics, feature importances, a multi-day recursive forecast on
a candlestick chart, and a CSV download of the forecast.

Run:  streamlit run stonkAI.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Optional XGBoost
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

REQUIRED_COLS = ["open", "high", "low", "close", "volume"]
INDICATOR_COLS = ["ma5", "ma10", "ma20", "price_change", "rsi"]


# -----------------------
# Data helpers
# -----------------------
def normalize_columns(df: pd.DataFrame, ticker: str = "") -> pd.DataFrame:
    """Flatten yfinance-style columns to lowercase names like 'date', 'close'."""
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join(str(i) for i in col if i) for col in df.columns]

    df.columns = [str(c).strip().lower() for c in df.columns]

    # 'open_aapl' -> 'open'
    if ticker:
        suffix = f"_{ticker.lower()}"
        df = df.rename(columns={c: c[: -len(suffix)] for c in df.columns if c.endswith(suffix)})

    if "close" not in df.columns and "adj close" in df.columns:
        df = df.rename(columns={"adj close": "close"})
    return df


@st.cache_data(show_spinner=False, ttl=3600)
def download_prices(ticker: str, period: str, interval: str) -> pd.DataFrame:
    raw = yf.download(ticker, period=period, interval=interval, auto_adjust=False, progress=False)
    if raw.empty:
        return raw
    return normalize_columns(raw.reset_index(), ticker)


def read_upload(uploaded) -> pd.DataFrame:
    if uploaded.name.lower().endswith(".xlsx"):
        df = pd.read_excel(uploaded)
    else:
        df = pd.read_csv(uploaded)
    return normalize_columns(df)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Moving averages, % change and RSI(14) from the close price.

    Early rows without enough history stay NaN and are dropped before training,
    instead of being back-filled with future values.
    """
    df = df.copy()
    close = df["close"].astype(float)
    df["close"] = close
    df["ma5"] = close.rolling(5).mean()
    df["ma10"] = close.rolling(10).mean()
    df["ma20"] = close.rolling(20).mean()
    df["price_change"] = close.pct_change() * 100
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    # No losses in the window means RSI = 100
    df["rsi"] = (100 - (100 / (1 + rs))).where(loss != 0, 100.0).where(loss.notna())
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    base = [f for f in ["close", "volume"] if f in df.columns]
    return base + [f for f in INDICATOR_COLS if f in df.columns]


def build_training_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Add the target: the next period's return (close[t+1] / close[t] - 1)."""
    out = df.copy()
    out["next_close"] = out["close"].shift(-1)
    out["target_return"] = out["next_close"] / out["close"] - 1
    return out.dropna(subset=features + ["target_return"])


def make_model(choice: str, n_estimators: int):
    if choice.startswith("XGBoost") and XGBOOST_AVAILABLE:
        return XGBRegressor(n_estimators=n_estimators, verbosity=0,
                            objective="reg:squarederror", n_jobs=-1, random_state=42)
    return RandomForestRegressor(n_estimators=n_estimators, n_jobs=-1, random_state=42)


def future_dates(dates: pd.Series, periods: int) -> pd.DatetimeIndex:
    """Next dates after the data: business days for daily data, else the usual gap."""
    dates = pd.to_datetime(dates)
    last = dates.iloc[-1]
    step = dates.diff().median()
    if pd.isna(step) or step <= pd.Timedelta(days=3):
        return pd.bdate_range(last + pd.Timedelta(days=1), periods=periods)
    return pd.DatetimeIndex([last + step * (i + 1) for i in range(periods)])


def recursive_forecast(df: pd.DataFrame, model, features: list[str], date_col: str,
                       periods: int, use_indicators: bool) -> pd.DataFrame:
    """Predict `periods` closes, feeding each prediction back in as history.

    Future volume is unknown, so the last known volume is carried forward.
    """
    history = df[[date_col] + [c for c in ["close", "volume"] if c in df.columns]].copy()
    history["close"] = history["close"].astype(float)
    dates = future_dates(history[date_col], periods)
    rows = []
    for date in dates:
        frame = add_indicators(history) if use_indicators else history
        last = frame.iloc[[-1]][features]
        pred_return = float(model.predict(last)[0])
        pred_close = float(history["close"].iloc[-1]) * (1 + pred_return)
        rows.append({"date": date, "predicted_close": pred_close})
        new_row = {date_col: date, "close": pred_close}
        if "volume" in history.columns:
            new_row["volume"] = history["volume"].iloc[-1]
        history = pd.concat([history, pd.DataFrame([new_row])], ignore_index=True)
    return pd.DataFrame(rows)


# -----------------------
# UI
# -----------------------
def load_data():
    st.sidebar.header("1) Data Source")
    data_source = st.sidebar.radio("Source", ["Yahoo Finance (download)", "Upload CSV (local)"])

    if data_source == "Yahoo Finance (download)":
        ticker = st.sidebar.text_input("Ticker (e.g. AAPL, TSLA, MSFT)", value="AAPL").strip().upper()
        period = st.sidebar.selectbox("History period", ["1y", "2y", "5y", "10y", "max"], index=2)
        interval = st.sidebar.selectbox("Interval", ["1d", "1wk", "1mo"], index=0)
        if st.sidebar.button("Download data"):
            with st.spinner("Downloading from Yahoo Finance..."):
                data = download_prices(ticker, period, interval)
            if data.empty:
                st.error("No data returned. Check ticker or period.")
                st.session_state.pop("prices", None)
                return None
            # Keep the data across reruns: any later widget change reruns the
            # script, and the button only reads as clicked on the first run.
            st.session_state["prices"] = data
            st.session_state["prices_label"] = f"{ticker} ({period}, {interval})"
        if "prices" in st.session_state:
            st.caption(f"Data: {st.session_state['prices_label']}")
            return st.session_state["prices"]
        return None

    uploaded = st.sidebar.file_uploader(
        "Upload CSV/XLSX (must contain date, open, high, low, close, volume)", type=["csv", "xlsx"]
    )
    if uploaded is None:
        return None
    try:
        return read_upload(uploaded)
    except Exception as e:
        st.error(f"Failed to read file: {e}")
        return None


def main():
    st.set_page_config(page_title="Stock Predictor", layout="wide")
    st.title("📈 Stock Price Predictor — Standalone Project")
    st.markdown(
        "Upload a CSV with historical OHLCV (date, open, high, low, close, volume) "
        "or download data from Yahoo Finance. Choose model, train, and forecast next-day / multi-day prices."
    )

    df = load_data()
    if df is None:
        st.write("Waiting for data. Use the sidebar to download from Yahoo Finance or upload a CSV.")
        return

    st.write("Columns detected:", df.columns.tolist())

    # Ensure a date column exists
    date_cols = [c for c in df.columns if "date" in c]
    if not date_cols:
        st.error("No date column found in dataset. Ensure there's a 'date' column.")
        return
    date_col = date_cols[0]
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        st.warning(f"Missing columns in dataset: {', '.join(missing)}")
    if "close" not in df.columns:
        st.error("Cannot train model without 'close' column.")
        return

    display_cols = [date_col] + [c for c in REQUIRED_COLS if c in df.columns]
    st.subheader("Raw data (head)")
    st.dataframe(df[display_cols].head(10))

    # -----------------------
    # Feature engineering
    # -----------------------
    st.sidebar.header("2) Feature engineering")
    use_indicators = st.sidebar.checkbox("Auto feature-engineer indicators (MA, RSI, returns)", value=True)
    if use_indicators:
        df = add_indicators(df)

    # -----------------------
    # Model & training options
    # -----------------------
    st.sidebar.header("3) Model & training")
    model_choice = st.sidebar.selectbox(
        "Choose model", options=["RandomForest (fast)", "XGBoost (if installed)"], index=0
    )
    if model_choice.startswith("XGBoost") and not XGBOOST_AVAILABLE:
        st.sidebar.warning("XGBoost not installed — RandomForest will be used instead.")
        model_choice = "RandomForest (fast)"

    test_size = st.sidebar.slider("Test set size (%)", 5, 40, 20)
    n_estimators = st.sidebar.number_input("n_estimators", min_value=50, max_value=1000, value=300, step=50)
    forecast_days = st.sidebar.slider("Forecast days (multi-day recursive)", 1, 30, 7)

    # -----------------------
    # Prepare training data
    # -----------------------
    features = feature_columns(df)
    df_model = build_training_frame(df, features)
    if len(df_model) < 30:
        st.error("Not enough rows to train. Use a longer history.")
        return

    X = df_model[features]
    y = df_model["target_return"]

    st.write(f"Using features: {', '.join(features)}")
    st.dataframe(df_model[[date_col] + features + ["next_close"]].tail(5))

    # Time-ordered split (no shuffling)
    split_index = int(len(X) * (1 - test_size / 100))
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train = y.iloc[:split_index]
    st.write(f"Training on {len(X_train)} rows — Testing on {len(X_test)} rows")

    model = make_model(model_choice, int(n_estimators))
    with st.spinner("Training model..."):
        model.fit(X_train, y_train)

    # -----------------------
    # Evaluate (in price terms)
    # -----------------------
    actual_next = df_model["next_close"].iloc[split_index:]
    pred_next = X_test["close"].to_numpy() * (1 + model.predict(X_test))
    mae = mean_absolute_error(actual_next, pred_next)
    rmse = np.sqrt(mean_squared_error(actual_next, pred_next))
    r2 = r2_score(actual_next, pred_next)

    st.subheader("Model performance (on test set)")
    col1, col2, col3 = st.columns(3)
    col1.metric("MAE", f"{mae:.4f}")
    col2.metric("RMSE", f"{rmse:.4f}")
    col3.metric("R²", f"{r2:.4f}")

    eval_df = pd.DataFrame({
        "date": df_model[date_col].iloc[split_index:].to_numpy(),
        "Actual next close": actual_next.to_numpy(),
        "Predicted next close": pred_next,
    })
    st.plotly_chart(
        px.line(eval_df, x="date", y=["Actual next close", "Predicted next close"],
                title="Test set: actual vs predicted"),
        width="stretch",
    )

    # Feature importance
    try:
        importances = model.feature_importances_
        imp_df = pd.DataFrame({"feature": features, "importance": importances}).sort_values(
            "importance", ascending=False
        )
        st.dataframe(imp_df)
        st.plotly_chart(px.bar(imp_df, x="feature", y="importance", title="Feature importances"),
                        width="stretch")
    except Exception:
        st.info("Model does not provide feature importances.")

    # -----------------------
    # Forecast
    # -----------------------
    st.subheader(f"Forecast: next {forecast_days} periods")
    forecast = recursive_forecast(df, model, features, date_col, forecast_days, use_indicators)

    history = df.tail(120)
    fig = go.Figure()
    if all(c in history.columns for c in ["open", "high", "low", "close"]):
        fig.add_trace(go.Candlestick(x=history[date_col], open=history["open"], high=history["high"],
                                     low=history["low"], close=history["close"], name="History"))
    else:
        fig.add_trace(go.Scatter(x=history[date_col], y=history["close"], name="History"))
    fig.add_trace(go.Scatter(x=forecast["date"], y=forecast["predicted_close"],
                             mode="lines+markers", name="Forecast"))
    fig.update_layout(xaxis_rangeslider_visible=False, height=450)
    st.plotly_chart(fig, width="stretch")

    st.dataframe(forecast)
    st.download_button("⬇️ Download forecast as CSV", forecast.to_csv(index=False).encode("utf-8"),
                       file_name="forecast.csv", mime="text/csv")
    st.caption("Educational demo. Not financial advice.")


if __name__ == "__main__":
    main()
