
import pandas as pd

df = pd.read_csv("airaware_dataset.csv")

for city in df["City"].unique():

    city_data = df[df["City"] == city]

    print("\n", city)
    print("Readings above 500:",
          (city_data["PM2.5"] > 500).sum())

    print("Maximum PM2.5:",
          city_data["PM2.5"].max())
