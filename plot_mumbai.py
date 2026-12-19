
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("airaware_dataset.csv")

mumbai = df[df["City"] == "Mumbai"]

plt.figure(figsize=(10, 5))

plt.hist(mumbai["PM2.5"], bins=40)

plt.title("Mumbai PM2.5 Distribution")
plt.xlabel("PM2.5")
plt.ylabel("Number of Readings")

plt.tight_layout()
plt.show()
