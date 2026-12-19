
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("airaware_dataset.csv")

df["Date"] = pd.to_datetime(df["Date"], utc=True)
df = df.sort_values(["City", "Date"])

# Create lag features
df["Previous_PM25"] = df.groupby("City")["PM2.5"].shift(1)
df["Previous_7_Days"] = df.groupby("City")["PM2.5"].shift(7)

df["Previous_Date"] = df.groupby("City")["Date"].shift(1)
df["Previous_7_Date"] = df.groupby("City")["Date"].shift(7)

# Keep only actual 1-day and 7-day previous readings
df.loc[
    (df["Date"] - df["Previous_Date"]).dt.days != 1,
    "Previous_PM25"
] = np.nan

df.loc[
    (df["Date"] - df["Previous_7_Date"]).dt.days != 7,
    "Previous_7_Days"
] = np.nan

df = df.dropna(subset=["Previous_PM25", "Previous_7_Days"])

# Date features
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day

# Features and target
X = df[[
    "Year", "Month", "Day",
    "Previous_PM25", "Previous_7_Days", "City"
]]

X = pd.get_dummies(X, columns=["City"])
y = df["PM2.5"]

# Chronological train-test split
split_date = df["Date"].quantile(0.8)

train = df["Date"] <= split_date
test = df["Date"] > split_date

X_train = X[train]
y_train = y[train]

X_test = X[test]
y_test = y[test]

# Model A: All training readings
model_a = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model_a.fit(X_train, y_train)

# Model B: Exclude training readings above 500
clean_train = y_train <= 500

model_b = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model_b.fit(
    X_train[clean_train],
    y_train[clean_train]
)

# Compare both models
for name, model in [
    ("Model A - All readings", model_a),
    ("Model B - Excluding training readings above 500", model_b)
]:
    predictions = model.predict(X_test)

    print("\n", name)
    print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
    print("RMSE:", round(np.sqrt(mean_squared_error(y_test, predictions)), 2))
    print("R2:", round(r2_score(y_test, predictions), 3))

print("\nTraining records:", len(y_train))
print("Model B training records:", clean_train.sum())
print("Test records:", len(y_test))

# City-wise performance of Model A
predictions = model_a.predict(X_test)

results = pd.DataFrame({
    "Date": df.loc[test, "Date"].values,
    "City": df.loc[test, "City"].values,
    "Actual": y_test.values,
    "Predicted": predictions
})

results["Error"] = abs(
    results["Actual"] - results["Predicted"]
)

print("\nCITY-WISE MODEL A ERRORS")

for city, group in results.groupby("City"):
    print(f"\n{city}")
    print("Records:", len(group))
    print("Average error:", round(group["Error"].mean(), 2))
    print("Maximum error:", round(group["Error"].max(), 2))

# Top 10 Mumbai prediction errors
mumbai_errors = results[results["City"] == "Mumbai"]

worst = mumbai_errors.sort_values(
    "Error", ascending=False
).head(10)

print("\nTOP 10 MUMBAI PREDICTION ERRORS")
print(worst.to_string(index=False))
