
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("airaware_dataset_flagged.csv")

df["Date"] = pd.to_datetime(df["Date"], utc=True)
df = df.sort_values(["City", "Date"])

df["Previous_PM25"] = df.groupby("City")["PM2.5"].shift(1)
df["Previous_7_Days"] = df.groupby("City")["PM2.5"].shift(7)

df["Previous_Date"] = df.groupby("City")["Date"].shift(1)
df["Previous_7_Date"] = df.groupby("City")["Date"].shift(7)

df.loc[(df["Date"] - df["Previous_Date"]).dt.days != 1, "Previous_PM25"] = np.nan
df.loc[(df["Date"] - df["Previous_7_Date"]).dt.days != 7, "Previous_7_Days"] = np.nan

df = df.dropna(subset=["Previous_PM25", "Previous_7_Days"])

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day

split_date = df["Date"].quantile(0.8)
train = df["Date"] <= split_date
test = df["Date"] > split_date

features = [
    "Year", "Month", "Day",
    "Previous_PM25", "Previous_7_Days", "City"
]

def evaluate(data, name):
    X = pd.get_dummies(data[features], columns=["City"])
    y = data["PM2.5"]

    X_train = X.loc[train.reindex(data.index, fill_value=False)]
    X_test = X.loc[test.reindex(data.index, fill_value=False)]
    y_train = y.loc[X_train.index]
    y_test = y.loc[X_test.index]

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print(f"\n{name}")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
    print("RMSE:", round(np.sqrt(mean_squared_error(y_test, predictions)), 2))
    print("R2:", round(r2_score(y_test, predictions), 3))
    results = pd.DataFrame({
        "City": data.loc[X_test.index, "City"].values,
        "Actual": y_test.values,
        "Predicted": predictions
    })

    print("\nCity-wise MAE:")

    for city, group in results.groupby("City"):
        mae = mean_absolute_error(
            group["Actual"],
            group["Predicted"]
        )
        print(city, ":", round(mae, 2))

# Model A: Train and test with all readings
evaluate(df, "MODEL A - ALL READINGS")

# Model B: Remove flagged readings from training only.
# Keep the same test set for a fair comparison.
clean_train = df.loc[train & (~df["Suspicious"].astype(bool))]
clean_data = pd.concat([clean_train, df.loc[test]])

evaluate(clean_data, "MODEL B - UNFLAGGED TRAINING DATA")
