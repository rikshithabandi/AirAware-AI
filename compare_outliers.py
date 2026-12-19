import pandas as pd

df = pd.read_csv("clean_mumbai.csv")

original = df["PM2.5"]
filtered = df[df["PM2.5"] <= 500]["PM2.5"]

print("ORIGINAL DATA")
print("Average:", round(original.mean(), 2))
print("Median:", round(original.median(), 2))

print("\nAFTER TEMPORARY EXCLUSION OF VALUES ABOVE 500")
print("Average:", round(filtered.mean(), 2))
print("Median:", round(filtered.median(), 2))