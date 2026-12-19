
import requests
import time
from getpass import getpass

API_KEY = getpass("Enter your OpenAQ API key: ")

headers = {"X-API-Key": API_KEY}

cities = {
    "Delhi": (28.6139, 77.2090),
    "Hyderabad": (17.3850, 78.4867),
    "Mumbai": (19.0760, 72.8777)
}

def get_data(url, params=None):
    for attempt in range(5):
        response = requests.get(
            url,
            headers=headers,
            params=params,
            timeout=30
        )

        if response.status_code == 429:
            wait = int(response.headers.get("Retry-After", 15))
            print(f"Rate limited. Waiting {wait} seconds...")
            time.sleep(wait)
            continue

        response.raise_for_status()
        time.sleep(2)
        return response.json()

    raise Exception("Rate limit persists. Try again later.")

for city, (lat, lon) in cities.items():
    print(f"\n{'=' * 45}")
    print(f"PM2.5 STATIONS: {city.upper()}")
    print("=" * 45)

    try:
        data = get_data(
            "https://api.openaq.org/v3/locations",
            {
                "coordinates": f"{lat},{lon}",
                "radius": 25000,
                "parameters_id": 2,
                "limit": 100
            }
        )

        for location in data.get("results", []):
            location_id = location.get("id")

            print(f"\nStation: {location.get('name')}")
            print(f"Location ID: {location_id}")

            sensor_data = get_data(
                f"https://api.openaq.org/v3/locations/{location_id}/sensors"
            )

            for sensor in sensor_data.get("results", []):
                parameter = sensor.get("parameter", {})

                if parameter.get("id") == 2:
                    print(f"PM2.5 Sensor ID: {sensor.get('id')}")

    except Exception as error:
        print(f"Error for {city}: {error}")
