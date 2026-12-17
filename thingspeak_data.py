
import requests
import pandas as pd
from getpass import getpass

# Enter your sir's ThingSpeak details
CHANNEL_ID = input("Enter ThingSpeak Channel ID: ")
API_KEY = getpass("Enter Read API Key: ")

# Fetch historical sensor data
url = f"https://api.thingspeak.com/channels/{CHANNEL_ID}/feeds.json"

params = {
    "api_key": API_KEY,
    "results": 8000
}

try:
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    result = response.json()

    # Convert sensor data into DataFrame
    df = pd.DataFrame(result["feeds"])

    # Save historical data
    if not df.empty:
        df.to_csv("thingspeak_dataset.csv", index=False)

        print("\nThingSpeak Connected Successfully!")
        print("Total Records:", len(df))
        print("\nAvailable Sensor Fields:")
        print(result["channel"])
        print("\nSensor Data:")
        print(df.head())

        print("\nDataset saved successfully!")

    else:
        print("No sensor data found!")

except Exception as e:
    print("Connection Error:", e)
