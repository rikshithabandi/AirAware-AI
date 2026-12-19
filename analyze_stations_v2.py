
import pandas as pd

df = pd.read_csv("airaware_dataset_v2.csv")

# Correct original station labels
station_names = {
    "clean_air_quality": "Delhi ITO",
    "clean_hyderabad": "Hyderabad Zoo Park",
    "clean_mumbai": "Mumbai Colaba"
}

df["Station"] = df["Station"].replace(station_names)

# Flag extreme readings without deleting them
df["High_PM25_Flag"] = df["PM2.5"] > 500

# Save a separate flagged dataset
df.to_csv("airaware_dataset_v2_flagged.csv", index=False)

print("Updated station names:")
print(df.groupby(["City", "Station"]).size())

print("\nPotential high readings by station:")
print(
    df[df["High_PM25_Flag"]]
    .groupby(["City", "Station"])
    .size()
)

print("\nTotal records:", len(df))
print("Flagged records:", df["High_PM25_Flag"].sum())

print("\nSaved: airaware_dataset_v2_flagged.csv")
