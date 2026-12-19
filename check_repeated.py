import pandas as pd

df = pd.read_csv("clean_mumbai.csv")

print("Repeated high PM2.5 values:")

for value in [985, 739]:
    group = df[df["PM2.5"] == value]

    print(f"\nValue: {value}")
    print("Count:", len(group))
    print("First date:", group["Date"].min())
    print("Last date:", group["Date"].max())
    print("Average coverage:", group["Coverage"].mean())