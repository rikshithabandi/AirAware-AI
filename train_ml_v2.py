
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_FILE = "airaware_dataset_v2_flagged.csv"
MODEL_FILE = "airaware_model_v2.pkl"
FEATURES_FILE = "model_features_v2.pkl"

print("AIR AWARE AI 2.0 - RANDOM FOREST TRAINING")
print("=" * 50)

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(DATA_FILE)

df["Date"] = (
    pd.to_datetime(df["Date"], utc=True)
    .dt.tz_convert("Asia/Kolkata")
    .dt.tz_localize(None)
    .dt.normalize()
)

df["PM2.5"] = pd.to_numeric(df["PM2.5"], errors="coerce")

df = df.dropna(
    subset=["Date", "PM2.5", "City", "Station"]
)

df = df.sort_values(["Station", "Date"]).copy()

print("Dataset loaded:", df.shape)

# ==========================================
# 3. CREATE PREVIOUS-OBSERVATION FEATURES
# ==========================================

feature_frames = []

for station, group in df.groupby("Station", sort=False):

    group = group.sort_values("Date").copy()

    values = group["PM2.5"]

    group["Previous_PM25"] = values.shift(1)
    group["Previous_2_Days"] = values.shift(2)
    group["Previous_3_Days"] = values.shift(3)
    group["Previous_7_Days"] = values.shift(7)

    group["Previous_3_Day_Average"] = (
        values.shift(1)
        .rolling(window=3)
        .mean()
    )

    group["Year"] = group["Date"].dt.year
    group["Month"] = group["Date"].dt.month
    group["Day"] = group["Date"].dt.day
    group["DayOfWeek"] = group["Date"].dt.dayofweek

    feature_frames.append(group)

data = pd.concat(feature_frames, ignore_index=True)

# Remove rows without enough previous observations.
data = data.dropna(
    subset=[
        "Previous_PM25",
        "Previous_2_Days",
        "Previous_3_Days",
        "Previous_7_Days",
        "Previous_3_Day_Average"
    ]
).copy()

print("Rows available for training:", len(data))

# ==========================================
# 4. PREPARE MODEL FEATURES
# ==========================================

numeric_features = [
    "Previous_PM25",
    "Previous_2_Days",
    "Previous_3_Days",
    "Previous_7_Days",
    "Previous_3_Day_Average",
    "Year",
    "Month",
    "Day",
    "DayOfWeek"
]

X = data[numeric_features + ["City", "Station"]].copy()

X = pd.get_dummies(
    X,
    columns=["City", "Station"],
    dtype=int
)

y = data["PM2.5"].copy()

feature_names = X.columns.tolist()

# ==========================================
# 5. CHRONOLOGICAL TRAIN / TEST SPLIT
# ==========================================

unique_dates = np.sort(data["Date"].unique())

split_index = int(len(unique_dates) * 0.80)

if split_index <= 0 or split_index >= len(unique_dates):
    raise ValueError("Not enough unique dates for chronological split.")

split_date = unique_dates[split_index]

train_mask = data["Date"] < split_date
test_mask = data["Date"] >= split_date

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("\nTRAINING INFORMATION")
print("-" * 40)
print("Training ends:", data.loc[train_mask, "Date"].max())
print("Testing starts:", data.loc[test_mask, "Date"].min())
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# 6. TRAIN RANDOM FOREST
# ==========================================

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    min_samples_leaf=2,
    n_jobs=-1
)

model.fit(X_train, y_train)

# ==========================================
# 7. EVALUATE RANDOM FOREST
# ==========================================

predictions = model.predict(X_test)

rf_mae = mean_absolute_error(y_test, predictions)
rf_rmse = np.sqrt(mean_squared_error(y_test, predictions))
rf_r2 = r2_score(y_test, predictions)

# Yesterday baseline: previous available observation.
baseline_predictions = data.loc[
    test_mask, "Previous_PM25"
]

baseline_mae = mean_absolute_error(
    y_test, baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

print("\nMODEL PERFORMANCE")
print("-" * 40)

print(
    f"Random Forest MAE:  {rf_mae:.2f}"
)
print(
    f"Random Forest RMSE: {rf_rmse:.2f}"
)
print(
    f"Random Forest R2:   {rf_r2:.4f}"
)

print(
    f"Yesterday MAE:      {baseline_mae:.2f}"
)
print(
    f"Yesterday RMSE:     {baseline_rmse:.2f}"
)

# ==========================================
# 8. TRAIN FINAL MODEL ON ALL ELIGIBLE DATA
# ==========================================

final_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    min_samples_leaf=2,
    n_jobs=-1
)

final_model.fit(X, y)

# ==========================================
# 9. SAVE MODEL AND FEATURE LIST
# ==========================================

joblib.dump(final_model, MODEL_FILE)
joblib.dump(feature_names, FEATURES_FILE)

print("\nSAVED FILES")
print("-" * 40)
print("Model:", MODEL_FILE)
print("Features:", FEATURES_FILE)

print("\nTRAINING COMPLETED SUCCESSFULLY")
