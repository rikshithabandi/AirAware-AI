import requests
import csv
from getpass import getpass

api_key = getpass("Enter OpenAQ API key: ")

url = "https://api.openaq.org/v3/sensors/12235583/days"
headers = {"X-API-Key": api_key}

all_data = []
page = 1

while True:
    params = {"limit": 100, "page": page}

    response = requests.get(url, headers=headers, params=params)

    if response.status_code != 200:
        print("Error:", response.status_code)
        print(response.text)
        break

    results = response.json()["results"]

    if not results:
        break

    for item in results:
        all_data.append([
            item["period"]["datetimeFrom"]["local"],
            item["value"],
            item["parameter"]["units"],
            item["coverage"]["percentComplete"]
        ])

    print("Downloaded page:", page)
    page += 1

with open("hyderabad_pm25.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Date", "PM2.5", "Unit", "Coverage"])
    writer.writerows(all_data)

print("Total Hyderabad records:", len(all_data))