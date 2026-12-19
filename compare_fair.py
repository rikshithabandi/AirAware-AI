
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load dataset
df = pd.read_csv("airaware_dataset.csv")

df["Date"] = pd.to_datetime(df["Date"], utc=True)
df = df.sort_values(["City", "Date"])

# Create exact calendar-day lag features
df["Previous_PM25"] = df.groupby("City")["PM2.5"].shift(1)
df["Previous_7_Days"] = df.groupby("City")["PM2.5"].shift(7)

df["Previous_Date"] = df.groupby("City")["Date"].shift(1)
df["Previous_7_Date"] = df.groupby("City")["Date"].shift(7)

df.loc[
    (df["Date"] - df["Previous_Date"]).dt.days != 1,
    "Previous_PM25"
] = np.nan

df.loc[
    (df["Date"] - df["Previous_7_Date"]).dt.days != 7,
    "Previous_7_Days"
] = np.nan

# Keep identical records for both models
df = df.dropna(
    subset=["Previous_PM25", "Previous_7_Days"]
).copy()

# Features
X = df[["Previous_PM25", "Previous_7_Days", "City"]]
y = df["PM2.5"]

X = pd.get_dummies(X, columns=["City"])

# Same chronological split
split_date = df["Date"].quantile(0.8)

train = df["Date"] <= split_date
test = df["Date"] > split_date

X_train = X.loc[train]
X_test = X.loc[test]
y_train = y.loc[train]
y_test = y.loc[test]

# Train Random Forest
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

rf_predictions = model.predict(X_test)

# Baseline predictions on the exact same test records
baseline_predictions = df.loc[test, "Previous_PM25"].values

# Results
results = pd.DataFrame({
    "City": df.loc[test, "City"].values,
    "Actual": y_test.values,
    "Random_Forest": rf_predictions,
    "Baseline": baseline_predictions
})

print("\nFAIR MODEL COMPARISON")

for city, group in results.groupby("City"):

    print(f"\n{city}")

    for model_name in ["Random_Forest", "Baseline"]:

        mae = mean_absolute_error(
            group["Actual"],
            group[model_name]
        )

        rmse = np.sqrt(mean_squared_error(
            group["Actual"],
            group[model_name]
        ))

        print(model_name)
        print("MAE:", round(mae, 2))
        print("RMSE:", round(rmse, 2))

print("\nComparison completed!")
