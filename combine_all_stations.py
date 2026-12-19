
import pandas as pd

files = {
    "Delhi": [
        "clean_air_quality.csv",
        "delhi_anand_vihar_pm25_clean.csv"
    ],
    "Hyderabad": [
        "clean_hyderabad.csv",
        "hyderabad_sanathnagar_pm25_clean.csv"
    ],
    "Mumbai": [
        "clean_mumbai.csv",
        "mumbai_powai_pm25_clean.csv"
    ]
}

all_data = []

for city, city_files in files.items():
    for filename in city_files:
        df = pd.read_csv(filename)

        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

        if "Station" not in df.columns:
            df["Station"] = filename.replace(".csv", "")

        df["City"] = city

        all_data.append(df)

combined = pd.concat(all_data, ignore_index=True)

combined = combined.dropna(subset=["Date", "PM2.5"])
combined = combined.sort_values(["City", "Station", "Date"])

combined.to_csv("airaware_dataset_v2.csv", index=False)

print("Combined dataset created!")
print("Total records:", len(combined))

print("\nRecords by city and station:")
print(combined.groupby(["City", "Station"]).size())

print("\nMissing values:")
print(combined.isnull().sum())

print("\nSaved: airaware_dataset_v2.csv")
