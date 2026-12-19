import pandas as pd

delhi = pd.read_csv("clean_air_quality.csv")
hyderabad = pd.read_csv("clean_hyderabad.csv")
mumbai = pd.read_csv("clean_mumbai.csv")

delhi["City"] = "Delhi"
hyderabad["City"] = "Hyderabad"
mumbai["City"] = "Mumbai"

combined = pd.concat(
    [delhi, hyderabad, mumbai],
    ignore_index=True
)

combined["Date"] = pd.to_datetime(combined["Date"], utc=True)

combined = combined.sort_values(["City", "Date"])

combined.to_csv("airaware_dataset.csv", index=False)

print("Total records:", len(combined))
print("\nRecords by city:")
print(combined["City"].value_counts())