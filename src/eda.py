
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from preprocessing import clean_training_data, add_eda_features

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "train.csv"
OUTPUT_DIR = ROOT / "outputs" / "eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

df = clean_training_data(df)

# Use a sample to reduce RAM usage.
if len(df) > 200000:
    df = df.sample(n=200000, random_state=42)

print("Preparing EDA features...")
df = add_eda_features(df)

# 1. Trip duration distribution (log scale)
plt.figure(figsize=(9, 6))
plt.hist(df["trip_duration_min"], bins=50)
plt.xscale("log")
plt.xlabel("Trip Duration (minutes) - Log Scale")
plt.ylabel("Frequency")
plt.title("Trip Duration Distribution")
plt.savefig(OUTPUT_DIR / "01_trip_duration.png", dpi=300)
plt.close()

# 2. Distance distribution
plt.figure(figsize=(9, 6))
plt.hist(df["distance_km"], bins=50)
plt.xlabel("Distance (km)")
plt.ylabel("Frequency")
plt.title("Trip Distance Distribution")
plt.savefig(OUTPUT_DIR / "02_distance.png", dpi=300)
plt.close()

# 3. Speed distribution
plt.figure(figsize=(9, 6))
plt.hist(df["speed_kmh"], bins=50)
plt.xlabel("Speed (km/h)")
plt.ylabel("Frequency")
plt.title("Taxi Speed Distribution")
plt.savefig(OUTPUT_DIR / "03_speed.png", dpi=300)
plt.close()

# 4. Passenger count
plt.figure(figsize=(9, 6))
df["passenger_count"].value_counts().sort_index().plot(kind="bar")
plt.xlabel("Passenger Count")
plt.ylabel("Number of Trips")
plt.title("Passenger Count Distribution")
plt.savefig(OUTPUT_DIR / "04_passenger_count.png", dpi=300)
plt.close()

# 5. Correlation heatmap
numeric = df.select_dtypes(include="number")
correlation = numeric.corr()

plt.figure(figsize=(11, 8))
plt.imshow(correlation, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(range(len(correlation.columns)), correlation.columns,
           rotation=90)
plt.yticks(range(len(correlation.columns)), correlation.columns)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "05_correlation_heatmap.png", dpi=300)
plt.close()

# 6. Target correlation
target_corr = correlation["trip_duration"].drop("trip_duration")
target_corr = target_corr.sort_values()

plt.figure(figsize=(9, 6))
target_corr.plot(kind="barh")
plt.xlabel("Correlation with Trip Duration")
plt.title("Feature Correlation with Target")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "06_target_correlation.png", dpi=300)
plt.close()

# 7. Trips by pickup hour
pickup = pd.to_datetime(df["pickup_datetime"])
hour_counts = pickup.dt.hour.value_counts().sort_index()

plt.figure(figsize=(9, 6))
hour_counts.plot(kind="bar")
plt.xlabel("Hour of Day")
plt.ylabel("Number of Trips")
plt.title("Trips by Pickup Hour")
plt.savefig(OUTPUT_DIR / "07_hourly_trips.png", dpi=300)
plt.close()

# 8. Trips by day of week
day_counts = pickup.dt.dayofweek.value_counts().sort_index()

plt.figure(figsize=(9, 6))
day_counts.plot(kind="bar")
plt.xlabel("Day of Week (0 = Monday)")
plt.ylabel("Number of Trips")
plt.title("Trips by Day of Week")
plt.savefig(OUTPUT_DIR / "08_weekly_trips.png", dpi=300)
plt.close()

# 9. Trips by month
month_counts = pickup.dt.month.value_counts().sort_index()

plt.figure(figsize=(9, 6))
month_counts.plot(kind="bar")
plt.xlabel("Month")
plt.ylabel("Number of Trips")
plt.title("Trips by Month")
plt.savefig(OUTPUT_DIR / "09_monthly_trips.png", dpi=300)
plt.close()

# 10. Distance vs trip duration
sample = df.sample(n=min(5000, len(df)), random_state=42)

plt.figure(figsize=(9, 6))
plt.scatter(
    sample["distance_km"],
    sample["trip_duration_min"],
    alpha=0.3
)
plt.xlabel("Distance (km)")
plt.ylabel("Trip Duration (minutes)")
plt.title("Distance vs Trip Duration")
plt.savefig(OUTPUT_DIR / "10_distance_vs_duration.png", dpi=300)
plt.close()

print("\nEDA completed successfully!")
print("10 charts saved in:", OUTPUT_DIR)
