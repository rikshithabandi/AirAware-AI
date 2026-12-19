
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("airaware_dataset_flagged.csv")

df["Date"] = pd.to_datetime(df["Date"], utc=True)
df = df.sort_values("Date")

# Select Delhi
delhi = df[df["City"] == "Delhi"].copy()

# Select longest continuous period
delhi = delhi[
    (delhi["Date"] >= "2025-08-01") &
    (delhi["Date"] <= "2025-10-24 23:59:59")
].copy()

delhi = delhi.sort_values("Date").reset_index(drop=True)

# Prepare PM2.5 values
values = delhi["PM2.5"].to_numpy()

# Create 7-day sequences
X = []
y = []

for i in range(7, len(values)):
    X.append(values[i-7:i])
    y.append(values[i])

X = np.array(X)
y = np.array(y)

print("Delhi LSTM dataset")
print("Continuous records:", len(values))
print("Input shape:", X.shape)
print("Target shape:", y.shape)

# Save prepared data
np.savez("delhi_lstm_data.npz", X=X, y=y)

print("Delhi LSTM data saved!")
