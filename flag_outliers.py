import pandas as pd

df = pd.read_csv("airaware_dataset.csv")

df["Suspicious"] = df["PM2.5"] > 500

print("Total records:", len(df))
print("Flagged records:", df["Suspicious"].sum())

print("\nFlagged records by city:")
print(df.groupby("City")["Suspicious"].sum())

df.to_csv("airaware_dataset_flagged.csv", index=False)

print("\nFlagged dataset saved!")