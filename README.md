# var-forecasting-sample
A simple VAR time-series forecasting and walk-forward backtesting sample for quantitative research applications.
"""
Quantitative Modeling Sample: VAR Forecasting with Simple Backtesting

Author: Ming Zhu
Description:
    Medium-complexity example demonstrating time-series preprocessing,
    VAR modeling, forecasting, and simple walk-forward backtesting.
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
import matplotlib.pyplot as plt


# -----------------------------
# 1. Generate synthetic macro data
# -----------------------------
np.random.seed(42)
n = 200

# Simulated variables: GDP growth, inflation, interest rate
gdp = np.cumsum(np.random.normal(0, 0.2, n)) + 2.0
inflation = np.cumsum(np.random.normal(0, 0.1, n)) + 1.0
interest_rate = np.cumsum(np.random.normal(0, 0.15, n)) + 3.0

data = pd.DataFrame(
    {
        "gdp": gdp,
        "inflation": inflation,
        "interest_rate": interest_rate,
    }
)

# Differencing to improve stationarity
diff_data = data.diff().dropna()

# -----------------------------
# 2. Fit initial VAR model
# -----------------------------
model = VAR(diff_data)
results = model.fit(maxlags=2)

print("Fitted VAR(2) summary (truncated):")
print(results.summary())


# -----------------------------
# 3. Walk-forward backtesting
# -----------------------------
forecast_horizon = 1
train_size = int(len(diff_data) * 0.8)
errors = []

for i in range(train_size, len(diff_data) - forecast_horizon):
    train = diff_data.iloc[:i]
    test = diff_data.iloc[i : i + forecast_horizon]

    # Refit model on expanding window
    model_i = VAR(train).fit(maxlags=2)
    pred = model_i.forecast(
        y=train.values[-model_i.k_ar :],
        steps=forecast_horizon,
    )

    error = test.values - pred
    errors.append(error)

errors = np.array(errors)  # shape: [T, horizon, n_series]
mae = np.mean(np.abs(errors), axis=0).flatten()

print("\nMean Absolute Error for each variable (1-step ahead):")
for col, e in zip(diff_data.columns, mae):
    print(f"{col}: {e:.4f}")


# -----------------------------
# 4. Forecast next step (using full sample)
# -----------------------------
next_forecast = results.forecast(
    y=diff_data.values[-results.k_ar :],
    steps=1,
)

print("\nNext-step forecast for differenced series:")
for col, val in zip(diff_data.columns, next_forecast[0]):
    print(f"{col}: {val:.4f}")


# -----------------------------
# 5. Plot example series
# -----------------------------
plt.figure(figsize=(10, 4))
plt.plot(diff_data["gdp"].values, label="GDP (differenced)")
plt.title("Synthetic GDP Differenced Series")
plt.xlabel("Time")
plt.ylabel("Δ GDP")
plt.legend()
plt.tight_layout()
plt.show()
