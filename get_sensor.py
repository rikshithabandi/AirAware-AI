import requests
from getpass import getpass

api_key = getpass("Enter OpenAQ API key: ")

url = "https://api.openaq.org/v3/sensors/12235926"

response = requests.get(url, headers={"X-API-Key": api_key})

if response.status_code == 200:
    sensor = response.json()["results"][0]
    print("Sensor:", sensor["name"])
    print("First reading:", sensor["datetimeFirst"])
    print("Last reading:", sensor["datetimeLast"])
else:
    print("Error:", response.status_code)
    print(response.text)