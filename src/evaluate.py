
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from preprocessing import add_features, clean_training_data


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "train.csv"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
print("Original rows:", len(df))

df = clean_training_data(df)
print("Clean rows:", len(df))

# Reproduce the exact 200,000-row training sample.
if len(df) > 200000:
    df = df.sample(n=200000, random_state=42)

print("Rows used:", len(df))

# Prepare features and target.
X = add_features(df)
y = np.log1p(df["trip_duration"].astype(float))

# Reproduce the exact stratified split used in train.py.
bins = pd.qcut(
    df["trip_duration"],
    q=10,
    labels=False,
    duplicates="drop"
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=bins
)

# Load the saved best model.
saved_data = joblib.load(MODEL_PATH)
model = saved_data["model"]

# Predict on unseen test data.
actual = np.expm1(y_test)
predicted = np.maximum(
    np.expm1(model.predict(X_test)),
    0
)

# Calculate evaluation metrics.
mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))
r2 = r2_score(actual, predicted)

residuals = actual - predicted

print("\nHELD-OUT TEST EVALUATION")
print("------------------------")
print("Model:", saved_data["model_name"])
print("Test samples:", len(actual))
print(f"MAE: {mae:.2f} seconds")
print(f"RMSE: {rmse:.2f} seconds")
print(f"R2 Score: {r2:.4f}")

# Save evaluation metrics.
metrics = {
    "model": saved_data["model_name"],
    "test_samples": len(actual),
    "MAE_seconds": float(mae),
    "RMSE_seconds": float(rmse),
    "R2": float(r2)
}

pd.DataFrame([metrics]).to_csv(
    OUTPUT_DIR / "test_evaluation.csv",
    index=False
)

# 1. Actual vs Predicted plot.
plt.figure(figsize=(9, 6))
plt.scatter(actual, predicted, alpha=0.35)

limit = max(float(actual.max()), float(predicted.max()))
plt.plot([0, limit], [0, limit], "r--")

plt.xlabel("Actual Duration (seconds)")
plt.ylabel("Predicted Duration (seconds)")
plt.title("Actual vs Predicted - Test Dataset")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "actual_vs_predicted_test.png",
    dpi=300
)
plt.show()

# 2. Residuals vs Predicted plot.
plt.figure(figsize=(9, 6))
plt.scatter(predicted, residuals, alpha=0.35)
plt.axhline(y=0, color="red", linestyle="--")

plt.xlabel("Predicted Duration (seconds)")
plt.ylabel("Residuals (seconds)")
plt.title("Residuals vs Predicted Values")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "residual_plot.png",
    dpi=300
)
plt.show()

# 3. Residual distribution.
plt.figure(figsize=(9, 6))
plt.hist(residuals, bins=50, edgecolor="black")

plt.xlabel("Prediction Error (seconds)")
plt.ylabel("Frequency")
plt.title("Distribution of Prediction Errors")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "residual_distribution.png",
    dpi=300
)
plt.show()

print("\nAll evaluation graphs saved successfully!")
print("Check the outputs folder.")
