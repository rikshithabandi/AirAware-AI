
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

# Load dataset
df = pd.read_csv("airaware_dataset.csv")

df["Date"] = pd.to_datetime(df["Date"], utc=True)
df = df.sort_values(["City", "Date"])

# Create lag features
df["Previous_PM25"] = df.groupby("City")["PM2.5"].shift(1)
df["Previous_7_Days"] = df.groupby("City")["PM2.5"].shift(7)

df["Previous_Date"] = df.groupby("City")["Date"].shift(1)
df["Previous_7_Date"] = df.groupby("City")["Date"].shift(7)

# Require exact calendar-day gaps
df.loc[
    (df["Date"] - df["Previous_Date"]).dt.days != 1,
    "Previous_PM25"
] = np.nan

df.loc[
    (df["Date"] - df["Previous_7_Date"]).dt.days != 7,
    "Previous_7_Days"
] = np.nan

df = df.dropna(
    subset=["Previous_PM25", "Previous_7_Days"]
).copy()

# Features
X = df[["Previous_PM25", "Previous_7_Days", "City"]]
y = df["PM2.5"]

X = pd.get_dummies(X, columns=["City"])

# Chronological split
split_date = df["Date"].quantile(0.8)

train = df["Date"] <= split_date
test = df["Date"] > split_date

X_train = X.loc[train]
X_test = X.loc[test]
y_train = y.loc[train]
y_test = y.loc[test]

# Train Gradient Boosting
model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluate
print("\nGRADIENT BOOSTING")
print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, predictions)), 2))

# Baseline comparison
baseline = df.loc[test, "Previous_PM25"].values

print("\nSIMPLE BASELINE")
print("MAE:", round(mean_absolute_error(y_test, baseline), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, baseline)), 2))

# Save model
joblib.dump(model, "airaware_gradient_model.pkl")

print("\nGradient Boosting model saved!")
