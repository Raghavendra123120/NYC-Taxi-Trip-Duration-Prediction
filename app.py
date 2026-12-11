
from flask import Flask, request, render_template_string, send_from_directory
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime
from src.preprocessing import add_features

app = Flask(__name__)

# Project folders
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
REPORT_DIR = OUTPUT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load trained model
MODEL_PATH = MODEL_DIR / "best_model.joblib"

loaded_model = joblib.load(MODEL_PATH)


def get_prediction_model(obj):
    """Extract the trained estimator from the saved model file."""

    if hasattr(obj, "predict"):
        return obj

    if isinstance(obj, dict):
        for key in ["model", "best_model", "estimator", "pipeline"]:
            value = obj.get(key)
            if hasattr(value, "predict"):
                return value

        for value in obj.values():
            if hasattr(value, "predict"):
                return value

    raise ValueError(
        "Trained model not found inside best_model.joblib. "
        "Please check the model file."
    )


model = get_prediction_model(loaded_model)


# HTML page
PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>NYC Taxi Trip Duration Prediction</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">

    <style>
        body {
            font-family: Arial, sans-serif;
            background: #eef2f7;
            margin: 0;
            padding: 25px;
        }

        .container {
            max-width: 850px;
            margin: auto;
            background: white;
            padding: 25px;
            border-radius: 12px;
            box-shadow: 0 3px 15px #0002;
        }

        h1, h2 {
            color: #17365d;
            text-align: center;
        }

        label {
            display: block;
            margin-top: 12px;
            font-weight: bold;
        }

        input, select {
            width: 100%;
            padding: 11px;
            margin-top: 5px;
            box-sizing: border-box;
            border: 1px solid #ccc;
            border-radius: 6px;
        }

        button, .download {
            display: inline-block;
            background: #1769aa;
            color: white;
            padding: 12px 18px;
            border: none;
            border-radius: 6px;
            margin-top: 18px;
            cursor: pointer;
            text-decoration: none;
        }

        button:hover, .download:hover {
            background: #104d80;
        }

        .section {
            margin-top: 30px;
            padding-top: 15px;
            border-top: 1px solid #ddd;
        }

        .result {
            background: #e8f5e9;
            padding: 18px;
            border-radius: 8px;
            margin-top: 20px;
            text-align: center;
        }

        .error {
            background: #ffebee;
            color: #b71c1c;
            padding: 12px;
            border-radius: 6px;
            margin-top: 15px;
        }

        .table {
            overflow-x: auto;
        }

        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }

        th, td {
            border: 1px solid #ddd;
            padding: 9px;
            text-align: center;
        }

        th {
            background: #1769aa;
            color: white;
        }

        .footer {
            text-align: center;
            color: #777;
            margin-top: 25px;
        }
    </style>
</head>

<body>
<div class="container">

    <h1>NYC Taxi Trip Duration Prediction</h1>
    <p style="text-align:center;">
        Machine Learning Based Taxi Trip Time Estimation
    </p>

    {% if error %}
        <div class="error">{{ error }}</div>
    {% endif %}

    <div class="section">
        <h2>Single Trip Prediction</h2>

        <form action="/predict" method="POST">

            <label>Vendor ID</label>
            <select name="vendor_id" required>
                <option value="1">Vendor 1</option>
                <option value="2">Vendor 2</option>
            </select>

            <label>Pickup Date and Time</label>
            <input type="datetime-local"
                   name="pickup_datetime" required>

            <label>Passenger Count</label>
            <input type="number" name="passenger_count"
                   min="1" max="6" value="1" required>

            <label>Pickup Longitude</label>
            <input type="number" step="any"
                   name="pickup_longitude" required>

            <label>Pickup Latitude</label>
            <input type="number" step="any"
                   name="pickup_latitude" required>

            <label>Dropoff Longitude</label>
            <input type="number" step="any"
                   name="dropoff_longitude" required>

            <label>Dropoff Latitude</label>
            <input type="number" step="any"
                   name="dropoff_latitude" required>

            <label>Store and Forward Flag</label>
            <select name="store_and_fwd_flag">
                <option value="N">No</option>
                <option value="Y">Yes</option>
            </select>

            <button type="submit">Predict Trip Duration</button>
        </form>
    </div>

    <div class="section">
        <h2>Batch Prediction</h2>

        <p>Upload a CSV file containing multiple taxi trips.</p>

        <p><b>Required columns:</b></p>
        <p>
            vendor_id, pickup_datetime, passenger_count,
            pickup_longitude, pickup_latitude,
            dropoff_longitude, dropoff_latitude
        </p>

        <p>Optional column: store_and_fwd_flag</p>

        <form action="/batch" method="POST"
              enctype="multipart/form-data">

            <input type="file" name="file"
                   accept=".csv" required>

            <button type="submit">Upload and Predict</button>
        </form>
    </div>

    {% if prediction is not none %}
        <div class="result">
            <h2>Prediction Result</h2>
            <h3>{{ prediction }} minutes</h3>
            <p>Estimated taxi trip duration</p>
            <a class="download"
               href="{{ url_for('download_file',
               filename=report_file) }}">
               Download TXT Report
            </a>
        </div>
    {% endif %}

    {% if batch_table %}
        <div class="section">
            <h2>Batch Prediction Results</h2>
            <div class="table">{{ batch_table | safe }}</div>

            <a class="download"
               href="{{ url_for('download_file',
               filename=csv_file) }}">
               Download CSV Results
            </a>

            <a class="download"
               href="{{ url_for('download_file',
               filename=report_file) }}">
               Download TXT Report
            </a>
        </div>
    {% endif %}

    <div class="footer">
        <p>Developed using Python, Flask and Machine Learning</p>
    </div>

</div>
</body>
</html>
"""


def predict_duration(raw_data):
    """Generate prediction using the trained ML pipeline."""

    features = add_features(raw_data)

    prediction_log = model.predict(features)

    # Convert log1p prediction back to seconds
    duration_seconds = float(np.expm1(prediction_log[0]))

    duration_seconds = max(0, duration_seconds)

    return duration_seconds / 60


@app.route("/")
def home():
    return render_template_string(
        PAGE,
        prediction=None,
        error=None,
        batch_table=None
    )


@app.route("/predict", methods=["POST"])
def predict():

    try:
        raw_data = pd.DataFrame([{
            "vendor_id": int(request.form["vendor_id"]),
            "pickup_datetime": pd.to_datetime(
                request.form["pickup_datetime"]
            ),
            "passenger_count": int(
                request.form["passenger_count"]
            ),
            "pickup_longitude": float(
                request.form["pickup_longitude"]
            ),
            "pickup_latitude": float(
                request.form["pickup_latitude"]
            ),
            "dropoff_longitude": float(
                request.form["dropoff_longitude"]
            ),
            "dropoff_latitude": float(
                request.form["dropoff_latitude"]
            ),
            "store_and_fwd_flag": request.form.get(
                "store_and_fwd_flag", "N"
            )
        }])

        # Basic input validation
        if not raw_data["passenger_count"].between(1, 6).all():
            raise ValueError("Passenger count must be between 1 and 6.")

        if not (
            raw_data["pickup_longitude"].between(-74.3, -73.5).all()
            and raw_data["dropoff_longitude"].between(-74.3, -73.5).all()
            and raw_data["pickup_latitude"].between(40.4, 41.0).all()
            and raw_data["dropoff_latitude"].between(40.4, 41.0).all()
        ):
            raise ValueError("Please enter valid NYC coordinates.")

        duration = predict_duration(raw_data)

        report_name = (
            f"single_report_{datetime.now():%Y%m%d_%H%M%S}.txt"
        )

        report_path = REPORT_DIR / report_name

        report_path.write_text(
            "NYC TAXI TRIP DURATION PREDICTION REPORT\n"
            "----------------------------------------\n"
            f"Prediction Date: {datetime.now()}\n"
            f"Vendor ID: {raw_data['vendor_id'][0]}\n"
            f"Passenger Count: {raw_data['passenger_count'][0]}\n"
            f"Predicted Duration: {duration:.2f} minutes\n",
            encoding="utf-8"
        )

        return render_template_string(
            PAGE,
            prediction=round(duration, 2),
            report_file=report_name,
            error=None,
            batch_table=None
        )

    except Exception as e:
        return render_template_string(
            PAGE,
            prediction=None,
            error=str(e),
            batch_table=None
        )


@app.route("/batch", methods=["POST"])
def batch_predict():

    try:
        if "file" not in request.files:
            raise ValueError("Please upload a CSV file.")

        file = request.files["file"]

        if file.filename == "" or not file.filename.lower().endswith(".csv"):
            raise ValueError("Please upload a valid CSV file.")

        data = pd.read_csv(file)

        required_columns = [
            "vendor_id",
            "pickup_datetime",
            "passenger_count",
            "pickup_longitude",
            "pickup_latitude",
            "dropoff_longitude",
            "dropoff_latitude"
        ]

        missing = [
            col for col in required_columns
            if col not in data.columns
        ]

        if missing:
            raise ValueError(
                "Missing CSV columns: " + ", ".join(missing)
            )

        if "store_and_fwd_flag" not in data.columns:
            data["store_and_fwd_flag"] = "N"

        data["pickup_datetime"] = pd.to_datetime(
            data["pickup_datetime"], errors="coerce"
        )

        numeric_columns = [
            "vendor_id",
            "passenger_count",
            "pickup_longitude",
            "pickup_latitude",
            "dropoff_longitude",
            "dropoff_latitude"
        ]

        for col in numeric_columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

        if data[required_columns].isnull().any().any():
            raise ValueError(
                "CSV contains missing or invalid required values."
            )

        if not data["passenger_count"].between(1, 6).all():
            raise ValueError("Passenger count must be between 1 and 6.")

        if not (
            data["pickup_longitude"].between(-74.3, -73.5).all()
            and data["dropoff_longitude"].between(-74.3, -73.5).all()
            and data["pickup_latitude"].between(40.4, 41.0).all()
            and data["dropoff_latitude"].between(40.4, 41.0).all()
        ):
            raise ValueError("CSV contains coordinates outside NYC bounds.")

        features = add_features(data)

        predictions_log = model.predict(features)
        predictions_seconds = np.expm1(predictions_log)

        data["predicted_duration_min"] = (
            np.maximum(predictions_seconds, 0) / 60
        ).round(2)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        csv_name = f"batch_results_{timestamp}.csv"
        report_name = f"batch_report_{timestamp}.txt"

        data.to_csv(REPORT_DIR / csv_name, index=False)

        report_text = (
            "NYC TAXI BATCH PREDICTION REPORT\n"
            "--------------------------------\n"
            f"Generated: {datetime.now()}\n"
            f"Total trips predicted: {len(data)}\n"
            f"Average predicted duration: "
            f"{data['predicted_duration_min'].mean():.2f} minutes\n"
        )

        (REPORT_DIR / report_name).write_text(
            report_text, encoding="utf-8"
        )

        display_columns = [
            "vendor_id",
            "passenger_count",
            "predicted_duration_min"
        ]

        table_html = data[display_columns].head(100).to_html(
            index=False,
            classes="table",
            border=0
        )

        return render_template_string(
            PAGE,
            prediction=None,
            error=None,
            batch_table=table_html,
            csv_file=csv_name,
            report_file=report_name
        )

    except Exception as e:
        return render_template_string(
            PAGE,
            prediction=None,
            error=str(e),
            batch_table=None
        )


@app.route("/download/<filename>")
def download_file(filename):

    return send_from_directory(
        REPORT_DIR,
        filename,
        as_attachment=True
    )


if __name__ == "__main__":
    print("NYC Taxi Prediction App is starting...")
    app.run(debug=True, host="127.0.0.1", port=5000)
