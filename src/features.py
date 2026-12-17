import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_features(df, freq_counts):

    df = df.copy()

    # 1. Load restaurant information
    restaurants = pd.read_csv(ROOT / "data" / "restaurants.csv")

    df["restaurant_id"] = pd.to_numeric(df["restaurant_id"], errors="raise")

    restaurants["restaurant_id"] = pd.to_numeric(
        restaurants["restaurant_id"], errors="raise"
    )

    # 2. Merge restaurant information
    df = df.merge(restaurants, on="restaurant_id", how="left", validate="many_to_one")

    if df["cuisine"].isna().any():
        raise ValueError("Restaurant matching failed.")

    # 3. Extract hour
    order_time = pd.to_datetime(df["order_ts"], errors="coerce")

    if order_time.isna().any():
        raise ValueError("Invalid order timestamps.")

    df["hour"] = order_time.dt.hour

    # 4. Peak hour
    df["peak_hour"] = ((df["hour"] >= 19) & (df["hour"] <= 21)).astype(int)

    # 5. Cyclical encoding
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)

    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # 6. Restaurant frequency
    df["restaurant_frequency"] = df["restaurant_id"].map(freq_counts).fillna(0)

    # 7. Distance and rain interaction
    rain = df["weather"].isin(["rain", "heavy_rain"]).astype(int)

    df["distance_rain_interaction"] = df["distance_km"] * rain

    # 8. Distance bands
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["short", "medium", "long"],
    )

    return df

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.impute import SimpleImputer


# Numeric features
NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "rider_load",
    "promo_used",
    "is_value_outlier",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "distance_rain_interaction"
]


# Categorical features
CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band"
]


def make_eta_preprocessor(linear=True):

    # Numeric preprocessing
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            drop="first" if linear else None,
            handle_unknown="ignore"
        ))
    ])

    # Combine preprocessing
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    return preprocessor
