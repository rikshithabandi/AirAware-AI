import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("airaware_dataset.csv")

average = df.groupby("City")["PM2.5"].mean()

average.plot(kind="bar", title="Average PM2.5 by City")

plt.ylabel("PM2.5 (µg/m³)")
plt.xlabel("City")
plt.tight_layout()
plt.show()