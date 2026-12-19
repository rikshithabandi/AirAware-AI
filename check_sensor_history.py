
import requests
import pandas as pd
import time
from getpass import getpass

API_KEY = getpass("Enter your OpenAQ API key: ")

headers = {"X-API-Key": API_KEY}

sensors = {
    "Delhi - Anand Vihar": 12235610,
    "Delhi - R K Puram": 12234787,
    "Hyderabad - Central University": 12242121,
    "Hyderabad - Sanathnagar": 12242129,
    "Mumbai - Powai": 12235896
}

def fetch_daily_data(sensor_id):
    all_records = []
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
                date_info = item.get("period", {}).get(
                    "datetimeFrom", {}
                )
                date_value = date_info.get("local")

                if date_value:
                    all_records.append({
                        "Date": date_value,
                        "PM2.5": item.get("value")
                    })

            print(f"  Downloaded page {page}")
            page += 1
            time.sleep(2)

        except requests.RequestException as error:
            print("Request failed:", error)
            break

    return all_records


def analyze_coverage(records):
    if not records:
        print("No daily records found.")
        return

    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    df = df.drop_duplicates(subset="Date").sort_values("Date")

    dates = pd.to_datetime(df["Date"])

    start = dates.min()
    end = dates.max()

    total_days = (end - start).days + 1
    missing_days = total_days - len(dates)

    longest_run = 1
    current_run = 1

    for i in range(1, len(dates)):
        difference = (dates.iloc[i] - dates.iloc[i - 1]).days

        if difference == 1:
            current_run += 1
            longest_run = max(longest_run, current_run)
        else:
            current_run = 1

    print("First daily record:", start.date())
    print("Last daily record:", end.date())
    print("Unique recorded days:", len(dates))
    print("Calendar days in range:", total_days)
    print("Missing days:", missing_days)
    print("Longest consecutive run:", longest_run, "days")


for station, sensor_id in sensors.items():
    print("\n" + "=" * 50)
    print(station)
    print("Sensor ID:", sensor_id)

    records = fetch_daily_data(sensor_id)
    analyze_coverage(records)

    time.sleep(3)

print("\nCoverage check completed.")
