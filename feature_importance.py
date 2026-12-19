
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

# Load dataset
df = pd.read_csv("airaware_dataset_flagged.csv")

# Prepare dates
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

df = df.dropna(subset=["Previous_PM25", "Previous_7_Days"])

# Create date features
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day

# Select features and target
features = [
    "Year",
    "Month",
    "Day",
    "Previous_PM25",
    "Previous_7_Days",
    "City"
]

X = pd.get_dummies(df[features], columns=["City"])
y = df["PM2.5"]

# Chronological training split
split_date = df["Date"].quantile(0.8)

train = df["Date"] <= split_date

X_train = X.loc[train]
y_train = y.loc[train]

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Feature importance
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nRANDOM FOREST FEATURE IMPORTANCE")
print(importance.to_string(index=False))

# Plot chart
plt.figure(figsize=(10, 6))
plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("AirAware AI 2.0 - Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
