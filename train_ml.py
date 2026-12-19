

import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv("airaware_dataset_flagged.csv")

df["Date"] = pd.to_datetime(df["Date"], utc=True)
df = df.sort_values(["City", "Date"]).copy()

# 2. Create historical lag features
grouped = df.groupby("City")["PM2.5"]

for lag in [1, 2, 3, 7]:
    df[f"Lag_{lag}"] = grouped.shift(lag)
    df[f"Date_{lag}"] = df.groupby("City")["Date"].shift(lag)

    df.loc[
        (df["Date"] - df[f"Date_{lag}"]).dt.days != lag,
        f"Lag_{lag}"
    ] = np.nan

# 3. Rolling average of previous 3 readings
df["Rolling_Avg_3"] = (
    df.groupby("City")["PM2.5"]
    .transform(lambda s: s.shift(1).rolling(3).mean())
)

# 4. Remove incomplete rows
df = df.dropna(
    subset=[
        "Lag_1", "Lag_2", "Lag_3",
        "Lag_7", "Rolling_Avg_3"
    ]
).copy()

# 5. Date features
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day

# 6. Prepare features
features = [
    "Year", "Month", "Day",
    "Lag_1", "Lag_2", "Lag_3",
    "Lag_7", "Rolling_Avg_3", "City"
]

X = pd.get_dummies(df[features], columns=["City"])
y = df["PM2.5"]

# 7. Chronological split
split_date = df["Date"].quantile(0.8)

train = df["Date"] <= split_date
test = df["Date"] > split_date

X_train = X.loc[train]
X_test = X.loc[test]

y_train = y.loc[train]
y_test = y.loc[test]

# 8. Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# 9. Evaluate model
predictions = model.predict(X_test)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, predictions)), 2))
print("R2:", round(r2_score(y_test, predictions), 3))

# 10. Save model and feature columns
joblib.dump(model, "airaware_model.pkl")
joblib.dump(list(X.columns), "model_features.pkl")

print("\nModel saved successfully!")
print("Feature columns saved successfully!")
