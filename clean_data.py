import pandas as pd

df = pd.read_csv("air_quality_pm25.csv", encoding="latin1")

# Keep records with at least 75% coverage
clean_df = df[df["Coverage"] >= 75].copy()

clean_df["Date"] = pd.to_datetime(clean_df["Date"])

clean_df = clean_df.sort_values("Date")

clean_df.to_csv("clean_air_quality.csv", index=False)

print("Original records:", len(df))
print("Clean records:", len(clean_df))
print("Removed records:", len(df) - len(clean_df))