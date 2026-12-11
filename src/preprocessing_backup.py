import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "vendor_id",
    "passenger_count",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "store_and_fwd_flag",
    "distance_km",
    "pickup_hour",
    "pickup_day",
    "pickup_month",
    "is_weekend",
]

def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create model features using information available at pickup time."""
    df = data.copy()

    pickup = pd.to_datetime(df["pickup_datetime"], errors="coerce")
    df["pickup_hour"] = pickup.dt.hour
    df["pickup_day"] = pickup.dt.dayofweek
    df["pickup_month"] = pickup.dt.month
    df["is_weekend"] = (pickup.dt.dayofweek >= 5).astype("int8")

    # Haversine distance between pickup and drop-off coordinates.
    lat1 = np.radians(df["pickup_latitude"].astype(float))
    lon1 = np.radians(df["pickup_longitude"].astype(float))
    lat2 = np.radians(df["dropoff_latitude"].astype(float))
    lon2 = np.radians(df["dropoff_longitude"].astype(float))

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    a = np.clip(a, 0, 1)
    df["distance_km"] = 6371.0 * 2 * np.arcsin(np.sqrt(a))

    df["store_and_fwd_flag"] = (
        df["store_and_fwd_flag"].astype(str).str.upper().map({"N": 0, "Y": 1}).fillna(0)
    )
    return df[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0)


def clean_training_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove invalid rows and extreme values before model training."""
    required = [
        "pickup_datetime", "vendor_id", "passenger_count",
        "pickup_longitude", "pickup_latitude",
        "dropoff_longitude", "dropoff_latitude",
        "store_and_fwd_flag", "trip_duration",
    ]
    df = df.dropna(subset=required).copy()

    # Broad NYC bounds remove obviously invalid GPS coordinates.
    nyc_bounds = (
        df["pickup_longitude"].between(-74.3, -73.5)
        & df["dropoff_longitude"].between(-74.3, -73.5)
        & df["pickup_latitude"].between(40.4, 41.0)
        & df["dropoff_latitude"].between(40.4, 41.0)
    )
    valid = (
        nyc_bounds
        & df["passenger_count"].between(1, 6)
        & df["trip_duration"].between(1, 7200)
    )
    return df.loc[valid].copy()
