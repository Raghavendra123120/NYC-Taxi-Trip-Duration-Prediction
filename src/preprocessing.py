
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
    "hour_of_day",
    "day_of_week",
    "month",
    "day_of_year",
]


def clean_training_data(df):
    df = df.copy()

    required = [
        "pickup_datetime",
        "dropoff_datetime",
        "vendor_id",
        "passenger_count",
        "pickup_longitude",
        "pickup_latitude",
        "dropoff_longitude",
        "dropoff_latitude",
        "store_and_fwd_flag",
        "trip_duration",
    ]

    df = df.dropna(subset=required)

    df["pickup_datetime"] = pd.to_datetime(
        df["pickup_datetime"], errors="coerce"
    )
    df["dropoff_datetime"] = pd.to_datetime(
        df["dropoff_datetime"], errors="coerce"
    )

    df = df.dropna(subset=["pickup_datetime", "dropoff_datetime"])

    actual_duration = (
        df["dropoff_datetime"] - df["pickup_datetime"]
    ).dt.total_seconds()

    valid = (
        actual_duration.between(60, 1800)
        & df["trip_duration"].between(60, 1800)
        & df["passenger_count"].between(1, 6)
        & df["pickup_longitude"].between(-74.3, -73.5)
        & df["dropoff_longitude"].between(-74.3, -73.5)
        & df["pickup_latitude"].between(40.4, 41.0)
        & df["dropoff_latitude"].between(40.4, 41.0)
    )

    df = df.loc[valid].copy()
    df["trip_duration"] = actual_duration.loc[df.index]

    return df

def add_eda_features(data):
    """Create additional features for exploratory data analysis."""

    df = data.copy()

    df["trip_duration_min"] = df["trip_duration"] / 60

    lat1 = np.radians(df["pickup_latitude"].astype(float))
    lon1 = np.radians(df["pickup_longitude"].astype(float))
    lat2 = np.radians(df["dropoff_latitude"].astype(float))
    lon2 = np.radians(df["dropoff_longitude"].astype(float))

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    df["distance_km"] = 6371.0 * 2 * np.arcsin(np.sqrt(a))

    df["speed_kmh"] = (
        df["distance_km"] / df["trip_duration_min"]
    ) * 60

    df["speed_kmh"] = df["speed_kmh"].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    return df

def add_features(data):
    """
    Generate the same model features used during training.
    """

    import numpy as np
    import pandas as pd

    df = data.copy()

    # Convert pickup datetime
    df["pickup_datetime"] = pd.to_datetime(
        df["pickup_datetime"], errors="coerce"
    )

    if df["pickup_datetime"].isna().any():
        raise ValueError("Invalid pickup_datetime value.")

    # Temporal features
    df["hour_of_day"] = df["pickup_datetime"].dt.hour
    df["day_of_week"] = df["pickup_datetime"].dt.dayofweek
    df["month"] = df["pickup_datetime"].dt.month
    df["day_of_year"] = df["pickup_datetime"].dt.dayofyear

    # Encode store and forward flag
    df["store_and_fwd_flag"] = (
        df["store_and_fwd_flag"]
        .astype(str)
        .str.upper()
        .map({"N": 0, "Y": 1})
    )

    if df["store_and_fwd_flag"].isna().any():
        raise ValueError("Invalid store_and_fwd_flag. Use N or Y.")

    # Haversine distance
    lat1 = np.radians(df["pickup_latitude"])
    lat2 = np.radians(df["dropoff_latitude"])

    lon1 = np.radians(df["pickup_longitude"])
    lon2 = np.radians(df["dropoff_longitude"])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    df["distance_km"] = (
        6371 * 2 * np.arcsin(np.sqrt(a))
    )

    # Exact feature order used by the training pipeline
    feature_columns = [
        "vendor_id",
        "passenger_count",
        "pickup_longitude",
        "pickup_latitude",
        "dropoff_longitude",
        "dropoff_latitude",
        "store_and_fwd_flag",
        "distance_km",
        "hour_of_day",
        "day_of_week",
        "month",
        "day_of_year"
    ]

    return df[feature_columns]



