import requests
from getpass import getpass

api_key = getpass("Enter API key: ")

url = "https://api.openaq.org/v3/sensors/12234753/days"

response = requests.get(
    url,
    headers={"X-API-Key": api_key},
    params={"limit": 100}
)

for item in response.json()["results"]:
    if item["coverage"]["percentComplete"] == 200:
        print("Date:", item["period"]["datetimeFrom"]["local"])
        print("Expected:", item["coverage"]["expectedCount"])
        print("Observed:", item["coverage"]["observedCount"])
        print("Completeness:", item["coverage"]["percentComplete"])
        break