
import pandas as pd
import numpy as np

from pathlib import Path
from scipy.sparse import issparse

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import (
    build_features,
    make_eta_preprocessor
)

# ==========================================
# 1. PROJECT PATH
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

# ==========================================
# 2. LOAD TRAINING DATA
# ==========================================

train = pd.read_csv(
    ROOT / "data" / "train.csv"
)

print("\nDataset loaded successfully!")

print("Training rows:", len(train))

# ==========================================
# 3. DEFINE TARGET
# ==========================================

target = "delivery_time_min"

y_train = train[target].copy()

X_train = train.drop(
    columns=[target]
).copy()

# ==========================================
# 4. RESTAURANT FREQUENCY
# ==========================================

freq_counts = (
    train["restaurant_id"]
    .value_counts()
    .to_dict()
)

print("Restaurant frequency calculated!")

# ==========================================
# 5. BUILD LINEAR PREPROCESSING PIPELINE
# ==========================================

linear_pipeline = Pipeline([

    (
        "features",
        FunctionTransformer(
            build_features,
            kw_args={
                "freq_counts": freq_counts
            },
            validate=False
        )
    ),

    (
        "preprocessor",
        make_eta_preprocessor(linear=True)
    )

])

# ==========================================
# 6. FIT AND TRANSFORM TRAINING DATA
# ==========================================

X_transformed = linear_pipeline.fit_transform(
    X_train,
    y_train
)

# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\nETA PREPROCESSING TEST")
print("----------------------")

print("Original rows:", len(X_train))

print(
    "Transformed rows:",
    X_transformed.shape[0]
)

print(
    "Transformed columns:",
    X_transformed.shape[1]
)

# ==========================================
# 8. VERIFY ROW COUNT
# ==========================================

assert X_transformed.shape[0] == len(X_train), (
    "Row count mismatch!"
)

print("\nRow count check passed!")

# ==========================================
# 9. VERIFY MISSING VALUES
# ==========================================

if issparse(X_transformed):

    missing_values = np.isnan(
        X_transformed.data
    ).any()

else:

    missing_values = np.isnan(
        X_transformed
    ).any()

assert not missing_values, (
    "Missing values found after preprocessing!"
)

print("Missing-value check passed!")

# ==========================================
# 10. VERIFY TARGET
# ==========================================

assert y_train.notna().all(), (
    "Missing values found in target!"
)

print("Target verification passed!")

# ==========================================
# 11. CREATE TREE PREPROCESSOR
# ==========================================

tree_preprocessor = make_eta_preprocessor(
    linear=False
)

assert tree_preprocessor is not None

print("Tree preprocessing configuration created!")

# ==========================================
# 12. FINAL RESULTS
# ==========================================

print("\n================================")
print("ALL PREPROCESSING CHECKS PASSED!")
print("================================")

print("Linear preprocessing: SUCCESS")
print("Tree preprocessing: SUCCESS")
print("Training rows:", len(X_train))
print("Feature columns:", X_transformed.shape[1])