
import pandas as pd
from pathlib import Path

from src.features import build_features

ROOT = Path(__file__).resolve().parents[1]

# Load training data
train = pd.read_csv(
    ROOT / "data" / "train.csv"
)

# Restaurant frequency from training data only
freq_counts = (
    train["restaurant_id"]
    .value_counts()
    .to_dict()
)

# Select 100 records
sample = train.head(100).copy()

# Apply feature engineering
featured_train = build_features(
    sample,
    freq_counts
)

# Required features
required_features = [
    "hour",
    "peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "distance_rain_interaction",
    "distance_band",
    "cuisine",
    "rating",
    "avg_prep_min",
    "price_tier"
]

# Verify columns
for feature in required_features:
    assert feature in featured_train.columns, (
        f"Missing feature: {feature}"
    )

# Verify row count
assert len(featured_train) == 100

# Verify cyclical features
assert featured_train["hour_sin"].between(-1, 1).all()
assert featured_train["hour_cos"].between(-1, 1).all()

# Verify peak hour
assert set(featured_train["peak_hour"].unique()).issubset({0, 1})

print("\nETA FEATURE ENGINEERING TEST")
print("-----------------------------")
print("Input rows:", len(sample))
print("Output rows:", len(featured_train))

print("\nAll feature engineering checks passed!")
