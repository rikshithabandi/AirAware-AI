import pandas as pd

df = pd.read_csv("airaware_dataset.csv")
df["Date"] = pd.to_datetime(df["Date"], utc=True)

start = "2026-04-28"
end = "2026-05-03"

period = df[
    (df["Date"] >= start) &
    (df["Date"] < end)
]

print(period[["Date", "City", "PM2.5", "Coverage"]]
      .sort_values(["Date", "City"])
      .to_string(index=False))