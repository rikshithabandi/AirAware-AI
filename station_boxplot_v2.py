
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("airaware_dataset_v2_flagged.csv")

plt.figure(figsize=(12, 6))

df.boxplot(
    column="PM2.5",
    by="Station",
    rot=35,
    grid=False
)

plt.title("PM2.5 Distribution Across Six Stations")
plt.suptitle("")
plt.xlabel("Monitoring Station")
plt.ylabel("PM2.5")
plt.tight_layout()

plt.savefig("station_boxplot_v2.png")
plt.show()

print("Boxplot saved successfully.")
