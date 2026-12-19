
import pandas as pd

files = [
    "delhi_anand_vihar_pm25.csv",
    "hyderabad_sanathnagar_pm25.csv",
    "mumbai_powai_pm25.csv"
]

for filename in files:
    df = pd.read_csv(filename)

    original_count = len(df)

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Coverage"] = pd.to_numeric(df["Coverage"], errors="coerce")
    df["PM2.5"] = pd.to_numeric(df["PM2.5"], errors="coerce")

    df = df.dropna(subset=["Date", "Coverage", "PM2.5"])

    df = df[df["Coverage"] >= 75].copy()

    df = df.sort_values("Date")
    df = df.drop_duplicates(subset=["Date"])

    output_file = filename.replace(".csv", "_clean.csv")
    df.to_csv(output_file, index=False)

    print("\n", filename)
    print("Original records:", original_count)
    print("Clean records:", len(df))
    print("Removed records:", original_count - len(df))
    print("Date range:", df["Date"].min(), "to", df["Date"].max())
    print("Saved:", output_file)

print("\nAll new station datasets cleaned.")
