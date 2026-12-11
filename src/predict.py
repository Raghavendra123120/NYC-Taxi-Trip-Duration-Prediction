from pathlib import Path
import joblib
import pandas as pd

from preprocessing import add_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"


def main():
    if not MODEL_PATH.exists():
        print("Model not found. First run: python src/train.py")
        return

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    model_name = bundle["model_name"]

    # Edit these example trip details to test another journey.
    new_trip = pd.DataFrame([{
        "vendor_id": 2,
        "pickup_datetime": "2016-06-15 08:30:00",
        "passenger_count": 1,
        "pickup_longitude": -73.9851,
        "pickup_latitude": 40.7589,
        "dropoff_longitude": -73.9855,
        "dropoff_latitude": 40.7484,
        "store_and_fwd_flag": "N",
    }])

    features = add_features(new_trip)
    predicted_log_seconds = model.predict(features)[0]
    predicted_seconds = max(0.0, float(__import__("numpy").expm1(predicted_log_seconds)))
    predicted_minutes = predicted_seconds / 60

    print("\nNYC TAXI TRIP DURATION PREDICTION")
    print("--------------------------------")
    print(f"Model: {model_name}")
    print(f"Predicted duration: {predicted_seconds:.0f} seconds")
    print(f"Predicted duration: {predicted_minutes:.2f} minutes")


if __name__ == "__main__":
    main()
