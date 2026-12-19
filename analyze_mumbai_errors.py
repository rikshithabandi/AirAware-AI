
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor

# Load data
df = pd.read_csv("airaware_dataset.csv")

df["Date"] = pd.to_datetime(df["Date"], utc=True)
df = df.sort_values(["City", "Date"])

# Create lag features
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

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X.loc[train], y.loc[train])

predictions = model.predict(X.loc[test])

# Collect predictions
results = pd.DataFrame({
    "Date": df.loc[test, "Date"].values,
    "City": df.loc[test, "City"].values,
    "Actual": y.loc[test].values,
    "Predicted": predictions
})

# Calculate errors
results["Error"] = abs(
    results["Actual"] - results["Predicted"]
)

# Mumbai only
mumbai = results[results["City"] == "Mumbai"]

print("\nMUMBAI LARGEST PREDICTION ERRORS")

print(
    mumbai.sort_values(
        "Error",
        ascending=False
    )[["Date", "Actual", "Predicted", "Error"]].head(10)
)

print("\nMUMBAI ERROR SUMMARY")
print("Average error:", round(mumbai["Error"].mean(), 2))
print("Maximum error:", round(mumbai["Error"].max(), 2))
print("\nMUMBAI SPIKE PERIOD INPUTS")

print(
    df.loc[
        (df["City"] == "Mumbai") &
        (df["Date"] >= "2026-04-26") &
        (df["Date"] <= "2026-05-04"),
        ["Date", "PM2.5", "Previous_PM25", "Previous_7_Days"]
    ].to_string(index=False)
)
print("\nMUMBAI READINGS ABOVE 500")

high_values = df[
    (df["City"] == "Mumbai") &
    (df["PM2.5"] > 500)
]

print("Total suspicious readings:", len(high_values))

print(
    high_values[
        ["Date", "PM2.5", "Previous_PM25", "Previous_7_Days"]
    ].to_string(index=False)
)
print("\nREPEATED HIGH PM2.5 VALUES")

print(
    high_values["PM2.5"]
    .value_counts()
    .head(10)
)
print("\nDATES OF REPEATED EXTREME VALUES")

repeated = high_values[
    high_values["PM2.5"].isin([739, 985])
]

print(
    repeated.groupby("PM2.5")["Date"]
    .agg(["min", "max", "count"])
)
print("\nCOVERAGE OF REPEATED EXTREME VALUES")

print(
    repeated.groupby("PM2.5")["Coverage"]
    .agg(["count", "mean", "min", "max"])
)