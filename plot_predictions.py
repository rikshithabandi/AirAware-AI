
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import numpy as np

df = pd.read_csv("airaware_dataset.csv")
df["Date"] = pd.to_datetime(df["Date"], utc=True)
df = df.sort_values(["City", "Date"])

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

df = df.dropna(subset=["Previous_PM25", "Previous_7_Days"]).copy()

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day

X = df[[
    "Year", "Month", "Day",
    "Previous_PM25", "Previous_7_Days", "City"
]]

y = df["PM2.5"]
X = pd.get_dummies(X, columns=["City"])

split_date = df["Date"].quantile(0.8)
train = df["Date"] <= split_date
test = df["Date"] > split_date

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X.loc[train], y.loc[train])

predictions = model.predict(X.loc[test])

results = pd.DataFrame({
    "Date": df.loc[test, "Date"].values,
    "City": df.loc[test, "City"].values,
    "Actual": y.loc[test].values,
    "Predicted": predictions
})

for city in ["Delhi", "Hyderabad", "Mumbai"]:
    city_data = results[results["City"] == city].sort_values("Date")

    plt.figure(figsize=(10, 5))
    plt.plot(city_data["Date"], city_data["Actual"], label="Actual")
    plt.plot(city_data["Date"], city_data["Predicted"], label="Predicted")

    plt.title(f"{city}: Actual vs Predicted PM2.5")
    plt.xlabel("Date")
    plt.ylabel("PM2.5 (µg/m³)")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
