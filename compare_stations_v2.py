
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("airaware_dataset_v2_flagged.csv")

# Station-level statistics
stats = df.groupby(["City", "Station"])["PM2.5"].agg(
    ["count", "mean", "median", "std", "min", "max"]
)

print("STATION COMPARISON")
print(stats.round(2))

# Bar chart: mean PM2.5
plt.figure(figsize=(11, 6))

means = df.groupby("Station")["PM2.5"].mean().sort_values()

means.plot(kind="bar")

plt.title("Average PM2.5 by Monitoring Station")
plt.xlabel("Station")
plt.ylabel("PM2.5")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig("station_comparison_v2.png")
plt.show()

# Bar chart: median PM2.5
plt.figure(figsize=(11, 6))

medians = df.groupby("Station")["PM2.5"].median().sort_values()

medians.plot(kind="bar")

plt.title("Median PM2.5 by Monitoring Station")
plt.xlabel("Station")
plt.ylabel("PM2.5")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig("station_median_v2.png")
plt.show()

print("\nCharts saved successfully.")
