
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv("airaware_dataset_flagged.csv")

df["Date"] = pd.to_datetime(df["Date"], utc=True)
df = df.sort_values(["City", "Date"]).copy()

# 2. Create historical features
grouped = df.groupby("City")["PM2.5"]

for lag in [1, 2, 3, 7]:
    df[f"Lag_{lag}"] = grouped.shift(lag)
    df[f"Date_{lag}"] = df.groupby("City")["Date"].shift(lag)

    # Keep only exact calendar-day lags
    df.loc[
        (df["Date"] - df[f"Date_{lag}"]).dt.days != lag,
        f"Lag_{lag}"
    ] = np.nan

# 3. Calculate rolling average using previous 3 readings
df["Rolling_Avg_3"] = (
    df.groupby("City")["PM2.5"]
    .transform(lambda s: s.shift(1).rolling(3).mean())
)

# 4. Remove rows with missing historical features
df = df.dropna(
    subset=["Lag_1", "Lag_2", "Lag_3", "Lag_7", "Rolling_Avg_3"]
).copy()

# 5. Date features
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day

# 6. Select features
features = [
    "Year", "Month", "Day",
    "Lag_1", "Lag_2", "Lag_3", "Lag_7",
    "Rolling_Avg_3", "City"
]

X = pd.get_dummies(df[features], columns=["City"])
y = df["PM2.5"]

# 7. Chronological train-test split
split_date = df["Date"].quantile(0.8)

train = df["Date"] <= split_date
test = df["Date"] > split_date

X_train = X.loc[train]
X_test = X.loc[test]

y_train = y.loc[train]
y_test = y.loc[test]

# 8. Train Random Forest
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# 9. Yesterday baseline
baseline = df.loc[test, "Lag_1"]

# 10. Evaluation
def evaluate(name, actual, predicted):
    print(f"\n{name}")
    print("MAE:", round(mean_absolute_error(actual, predicted), 2))
    print("RMSE:", round(np.sqrt(mean_squared_error(actual, predicted)), 2))
    print("R2:", round(r2_score(actual, predicted), 3))

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

evaluate("IMPROVED RANDOM FOREST", y_test, predictions)
evaluate("YESTERDAY BASELINE", y_test, baseline)

print("\nComparison completed!")
