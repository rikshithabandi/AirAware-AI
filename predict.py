
import joblib
import pandas as pd

# Load model
model = joblib.load("airaware_model.pkl")

# Get input
city = input("Enter city (Delhi/Hyderabad/Mumbai): ")
previous_pm25 = float(input("Enter previous PM2.5 reading: "))
previous_7_days = float(input("Enter previous available reading: "))

# Get today's date
today = pd.Timestamp.now()

# Prepare input
data = pd.DataFrame([{
    "Year": today.year,
    "Month": today.month,
    "Day": today.day,
    "Previous_PM25": previous_pm25,
    "Previous_7_Days": previous_7_days,
    "City": city
}])

data = pd.get_dummies(data, columns=["City"])

# Match training columns
data = data.reindex(columns=model.feature_names_in_, fill_value=0)

# Predict
prediction = model.predict(data)[0]

print("\nPredicted PM2.5:", round(prediction, 2))
