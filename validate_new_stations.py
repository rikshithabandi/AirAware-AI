
import pandas as pd

files = [
    "delhi_anand_vihar_pm25.csv",
    "hyderabad_sanathnagar_pm25.csv",
    "mumbai_powai_pm25.csv"
]

for filename in files:
    print("\n" + "=" * 45)
    print("FILE:", filename)

    df = pd.read_csv(filename)

    print("Shape:", df.shape)
    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate dates:", df["Date"].duplicated().sum())

    print("\nCoverage summary:")
    print(df["Coverage"].describe())

    print("\nPM2.5 summary:")
    print(df["PM2.5"].describe())

    print("\nRows with coverage below 75%:",
          (df["Coverage"] < 75).sum())

print("\nValidation completed.")
