# stonkAI 📈

A Streamlit app that trains a machine-learning model on historical stock prices and
forecasts the next few days.

> ⚠️ Educational project. Not financial advice.

## Features

- Data from **Yahoo Finance** (any ticker, 1y to max history, daily/weekly/monthly) or
  your own **CSV/XLSX** with `date, open, high, low, close, volume` columns
- Technical indicators: 5/10/20-period moving averages, % change, RSI(14)
- **RandomForest** (default) or **XGBoost** (if installed)
- Time-ordered train/test split with MAE, RMSE and R² on the test set
- Actual-vs-predicted chart and feature importances
- **Multi-day recursive forecast** on a candlestick chart, downloadable as CSV

## How the model works

The model predicts the **next period's return** (`close[t+1] / close[t] - 1`) from today's
close, volume and indicators, then converts it back into a price. Tree models cannot
predict values above the highest price they were trained on, so predicting raw prices
would make forecasts go flat whenever a stock reaches new highs.

For multi-day forecasts each predicted close is fed back in as history, the indicators
are recomputed, and the last known volume is carried forward.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run stonkAI.py
```

Optional: `pip install xgboost` to enable the XGBoost model.

## Tests

```bash
pip install pytest
pytest
```

## Repository contents

| Path | What it is |
| --- | --- |
| `stonkAI.py` | The Streamlit app |
| `tests/` | Unit tests for data cleaning, indicators, target and forecasting |
| `ml/cc/exercises/linear_regression_taxi.ipynb` | Google Machine Learning Crash Course exercise (Apache 2.0, © Google) |
