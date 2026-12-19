
import joblib

# Load saved model
model = joblib.load("airaware_model.pkl")

print("AirAware ML model loaded successfully!")
print("Model type:", type(model).__name__)
