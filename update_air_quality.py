
import os
import time
from pathlib import Path

import pandas as pd
import requests


# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

API_KEY = os.getenv("OPENAQ_API_KEY")

if not API_KEY:
    raise SystemExit(
        "OpenAQ API key not found. Set OPENAQ_API_KEY before running this script."
    )

BASE_URL = "https://api.openaq.org/v3"
DATA_FILE = Path(__file__).with_name("airaware_dataset_v2_flagged.csv")

# Existing six stations and their OpenAQ sensor IDs
STATIONS = [
    {"city": "Delhi", "station": "Delhi Anand Vihar", "sensor_id": 12235610},
    {"city": "Delhi", "station": "Delhi ITO", "sensor_id": 12234753},
    {"city": "Hyderabad", "station": "Hyderabad Sanathnagar", "sensor_id": 12242129},
    {"city": "Hyderabad", "station": "Hyderabad Zoo Park", "sensor_id": 12235583},
    {"city": "Mumbai", "station": "Mumbai Powai", "sensor_id": 12235896},
    {"city": "Mumbai", "station": "Mumbai Colaba", "sensor_id": 12235926},
]

session = requests.Session()
session.headers.update({"X-API-Key": API_KEY})


# -----------------------------------------
# FETCH DATA FROM OPENAQ
# -----------------------------------------

def fetch_sensor_data(sensor_id, city, station):
    records = []
    page = 1
    limit = 100

    print(f"\nFetching {station}...")

    while True:
        url = f"{BASE_URL}/sensors/{sensor_id}/days"
        params = {"limit": limit, "page": page}

        response = None

        for attempt in range(5):
            try:
                response = session.get(
                    url,
                    params=params,
                    timeout=40
                )

                if response.status_code == 429:
                    wait = int(response.headers.get("Retry-After", "10"))
                    print(f"Rate limited. Waiting {wait} seconds...")
                    time.sleep(wait)
                    continue

                if response.status_code >= 500:
                    time.sleep(5 * (attempt + 1))
                    continue

                response.raise_for_status()
                break

            except requests.RequestException as error:
                if attempt == 4:
                    print(f"Could not fetch {station}: {error}")
                    return records

                time.sleep(5 * (attempt + 1))

        if response is None or not response.ok:
            print(f"Request failed for {station}.")
            return records

        results = response.json().get("results", [])

        if not results:
            break

        for item in results:
            period = item.get("period", {})
            datetime_from = period.get("datetimeFrom", {})

            local_date = datetime_from.get("local")
            if not local_date:
                continue

            value = item.get("value")
            if value is None:
                continue

            coverage = item.get("coverage", {})
            percent_complete = coverage.get("percentComplete")

            parameter = item.get("parameter", {})
            unit = parameter.get("units", "µg/m³")

            records.append({
                "Date": pd.to_datetime(local_date).date(),
                "PM2.5": float(value),
                "Unit": unit,
                "Coverage": percent_complete,
                "Station": station,
                "City": city,
            })

        print(f"Page {page}: fetched {len(results)} records")

        if len(results) < limit:
            break

        page += 1
        time.sleep(1)

    print(f"Total fetched for {station}: {len(records)}")
    return records


# -----------------------------------------
# UPDATE EXISTING DATASET
# -----------------------------------------

def main():

    if not DATA_FILE.exists():
        raise SystemExit(f"Dataset not found: {DATA_FILE}")

    existing = pd.read_csv(DATA_FILE)

    required_columns = [
        "Date", "PM2.5", "Unit", "Coverage",
        "Station", "City"
    ]

    missing = [col for col in required_columns if col not in existing.columns]

    if missing:
        raise SystemExit(f"Dataset is missing columns: {missing}")

    existing["Date"] = pd.to_datetime(
        existing["Date"], errors="coerce"
    ).dt.date

    new_records = []

    for station_info in STATIONS:
        fetched = fetch_sensor_data(
            station_info["sensor_id"],
            station_info["city"],
            station_info["station"]
        )
        new_records.extend(fetched)

    if not new_records:
        print("\nNo new data was fetched. Existing dataset was not changed.")
        return

    new_df = pd.DataFrame(new_records)

    combined = pd.concat(
        [existing, new_df],
        ignore_index=True
    )

    # Keep one record per station and date.
    # Existing records are retained if a duplicate is returned.
    combined = combined.drop_duplicates(
        subset=["Station", "Date"],
        keep="first"
    )

    combined = combined.dropna(subset=["Date", "PM2.5"])

    # Preserve extreme values and flag them for investigation.
    combined["High_PM25_Flag"] = combined["PM2.5"] > 500

    combined = combined.sort_values(
        ["City", "Station", "Date"]
    ).reset_index(drop=True)

    # Keep the established dataset column structure.
    combined = combined[
        [
            "Date", "PM2.5", "Unit", "Coverage",
            "Station", "City", "High_PM25_Flag"
        ]
    ]

    old_count = len(existing)
    new_count = len(combined) - old_count

    # Save through a temporary file to reduce the risk of a partial write.
    temporary_file = DATA_FILE.with_suffix(".tmp")
    combined.to_csv(temporary_file, index=False)
    temporary_file.replace(DATA_FILE)

    print("\n-----------------------------------")
    print("AIR QUALITY DATA UPDATE COMPLETED")
    print("-----------------------------------")
    print(f"Previous records: {old_count}")
    print(f"New records added: {new_count}")
    print(f"Total records: {len(combined)}")
    print(f"Latest available date: {combined['Date'].max()}")
    print(f"Updated file: {DATA_FILE.name}")


if __name__ == "__main__":
    main()
