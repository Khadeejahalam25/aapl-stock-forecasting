# AAPL Stock Price Forecasting: Linear Regression vs ARIMA

A time series forecasting project comparing two approaches — **Linear Regression** and **ARIMA** — to predict Apple (AAPL) stock closing prices, including hyperparameter tuning and an honest evaluation of each model's limitations.

## Overview

This project explores two fundamentally different ways to forecast stock prices:

1. **Linear Regression** — predicts the next day's closing price using the current day's closing price as a single feature (a naive but common baseline in financial forecasting)
2. **ARIMA (AutoRegressive Integrated Moving Average)** — a classical time series model that uses the series' own past values and trend/seasonality structure to forecast future prices, tuned via grid search over its `(p, d, q)` parameters

## Dataset

`data/AAPL.csv` — daily historical AAPL stock data from 2005 to the present (~3,700 trading days), including OHLC prices, volume, and a wide range of pre-engineered technical indicators (moving averages, RSI, MACD, Bollinger Bands, etc.). Only `Close` price is used for these two tasks.

## Approach

**Task 1 — Linear Regression**
- Defined `Close_forecast` as the next day's closing price (shifted target)
- Split data chronologically: 80% train, 10% validation, 10% test
- Trained a simple Linear Regression model using the current day's close to predict the next day's close
- Evaluated using MAPE, MSE, RMSE, and R²

**Task 2 — ARIMA**
- Split data chronologically: 88% train, 10% validation, 2% test
- Fit an initial ARIMA(5,1,2) model as a baseline
- Ran a grid search over `p`, `d`, `q` combinations to minimize validation MSE
- Refit with the best parameters and evaluated on the test set
- Analyzed residuals to check model fit

## Results

| Model | Dataset | MAPE / MAE | RMSE | R² |
|---|---|---|---|---|
| Linear Regression | Test | MAPE: 1.55% | 6.53 | 0.990 |
| ARIMA(5,1,2) baseline | Test | MAE: 144.25 | 151.12 | -10.25 |
| ARIMA (tuned via grid search) | Test | MAE: 89.66 | 99.16 | -3.84 |

**AAPL Price History**

![Price History](assets/aapl_price_history.png)

**Linear Regression — Actual vs Predicted (Test Set)**

![LR Actual vs Predicted](assets/lr_actual_vs_predicted.png)

**ARIMA — Actual vs Predicted (Test Set)**

![ARIMA Test](assets/arima_test_actual_vs_predicted.png)

**ARIMA Residuals Distribution**

![ARIMA Residuals](assets/arima_residuals_hist.png)

### Key Finding

Linear Regression dramatically outperforms ARIMA here — but not because it's a better forecasting model. It works well *because* it's only predicting one day ahead using the previous day's price, which is a very strong signal for a random-walk-like series such as stock prices.

ARIMA, by contrast, is forecasting further into a test period where AAPL's price had grown well beyond the range seen in training — a classic case of a non-stationary, strongly trending series breaking a model that assumes the underlying statistical properties stay stable over time. Grid search improved the fit (test R² went from -10.25 to -3.84), but couldn't fully overcome this fundamental limitation. This highlights an important lesson in time series forecasting: **a good in-sample fit doesn't guarantee good out-of-sample extrapolation**, especially for financial data with long-term trends.

## Tech Stack

- **Python 3**
- **scikit-learn** — Linear Regression, evaluation metrics
- **statsmodels** — ARIMA implementation
- **pandas / numpy** — data handling
- **matplotlib** — visualization

## Project Structure

```
├── data/
│   └── AAPL.csv                  # Historical AAPL stock data
├── docs/
│   └── task_brief.pdf            # Original task specification
├── notebooks/
│   └── stock_price_forecasting.ipynb
├── assets/                       # Result visualizations
├── requirements.txt
├── LICENSE
└── README.md
```

## How to Run

```bash
git clone <your-repo-url>
cd aapl-stock-forecasting
pip install -r requirements.txt
jupyter notebook notebooks/stock_price_forecasting.ipynb
```

## Key Learnings

- How to frame a stock forecasting problem as supervised learning (next-day prediction) vs. classical time series modeling (ARIMA)
- Using grid search to tune ARIMA's `(p, d, q)` parameters against validation MSE
- Why strong in-sample/validation performance doesn't guarantee good test-set generalization for trending financial time series
- Evaluating forecasts with MAPE, MSE, RMSE, and R² and understanding when R² can go negative

## Future Improvements

- Apply differencing or log-transformation to make the series more stationary before modeling
- Compare against more modern approaches (Prophet, LSTM, or transformer-based time series models) that can better handle long-term trends
- Use walk-forward validation instead of a single train/val/test split for more realistic performance estimates
- Incorporate the technical indicators already present in the dataset (RSI, MACD, moving averages) as additional features

## License

This project is licensed under the [MIT License](LICENSE).
