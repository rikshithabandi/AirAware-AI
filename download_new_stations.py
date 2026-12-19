
import requests
import pandas as pd
import time
from getpass import getpass

API_KEY = getpass("Enter your OpenAQ API key: ")

headers = {"X-API-Key": API_KEY}

stations = {
    "Delhi_Anand_Vihar": 12235610,
    "Hyderabad_Sanathnagar": 12242129,
    "Mumbai_Powai": 12235896
}

def download_sensor(sensor_id):
    records = []
    page = 1

    while True:
        url = f"https://api.openaq.org/v3/sensors/{sensor_id}/days"

        try:
            response = requests.get(
                url,
                headers=headers,
                params={"limit": 100, "page": page},
                timeout=40
            )

            if response.status_code == 429:
                wait = int(response.headers.get("Retry-After", 30))
                print(f"Rate limited. Waiting {wait} seconds...")
                time.sleep(wait)
                continue

            if response.status_code >= 500:
                print("Server error. Retrying in 10 seconds...")
                time.sleep(10)
                continue

            response.raise_for_status()
            results = response.json().get("results", [])

            if not results:
                break

            for item in results:
                period = item.get("period", {})
                date_info = period.get("datetimeFrom", {})
                coverage = item.get("coverage", {})

                records.append({
                    "Date": date_info.get("local"),
                    "PM2.5": item.get("value"),
                    "Unit": item.get("parameter", {}).get("units"),
                    "Coverage": coverage.get("percentComplete")
                })

            print(f"Downloaded page {page}")
            page += 1
            time.sleep(2)

        except requests.RequestException as error:
            print("Download error:", error)
            break

    return records


for station, sensor_id in stations.items():
    print("\nDownloading:", station)

    records = download_sensor(sensor_id)

    if not records:
        print("No records downloaded for", station)
        continue

    df = pd.DataFrame(records)

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["PM2.5"] = pd.to_numeric(df["PM2.5"], errors="coerce")
    df["Coverage"] = pd.to_numeric(df["Coverage"], errors="coerce")

    df = df.dropna(subset=["Date", "PM2.5"])
    df = df.drop_duplicates(subset=["Date"])
    df = df.sort_values("Date")

    df["City"] = station.split("_")[0]
    df["Station"] = station.replace("_", " ")

    filename = f"{station.lower()}_pm25.csv"
    df.to_csv(filename, index=False)

    print("Saved:", filename)
    print("Records:", len(df))
    print("Date range:", df["Date"].min(), "to", df["Date"].max())

print("\nAll downloads completed.")
