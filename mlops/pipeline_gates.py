
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd


# Project paths
ROOT = Path(__file__).resolve().parents[1]

# Add project root so saved models can import src modules
sys.path.insert(0, str(ROOT))

TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"

ETA_MODEL_PATH = ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"


REQUIRED_COLUMNS = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
    "delivery_time_min",
    "cancelled",
]


def data_quality_gate():
    print("\n========== DATA QUALITY GATE ==========")

    if not TRAIN_PATH.exists():
        raise FileNotFoundError("Training dataset not found.")

    if not TEST_PATH.exists():
        raise FileNotFoundError("Test dataset not found.")

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in train.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing training columns: {missing_columns}"
        )

    missing_test_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in test.columns
    ]

    if missing_test_columns:
        raise ValueError(
            f"Missing test columns: {missing_test_columns}"
        )

    if train.empty or test.empty:
        raise ValueError("Training or test dataset is empty.")

    if train["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs found in training data.")

    if test["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs found in test data.")

    cancellation_share = train["cancelled"].mean()

    print(f"Training rows: {len(train)}")
    print(f"Test rows: {len(test)}")
    print(f"Cancellation share: {cancellation_share:.4f}")

    # Minimum 5% minority-class share
    if cancellation_share < 0.05:
        raise ValueError(
            "Cancellation minority-class share is below 5%."
        )

    print("DATA QUALITY GATE: PASSED")


def model_gate():
    print("\n========== MODEL GATE ==========")

    required_models = [
        ETA_MODEL_PATH,
        CANCEL_MODEL_PATH,
        THRESHOLD_PATH,
    ]

    for path in required_models:
        if not path.exists():
            raise FileNotFoundError(
                f"Required model artifact missing: {path.name}"
            )

    eta_model = joblib.load(ETA_MODEL_PATH)
    cancel_model = joblib.load(CANCEL_MODEL_PATH)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        threshold_info = json.load(file)

    threshold = float(threshold_info["threshold"])

    if not 0 <= threshold <= 1:
        raise ValueError("Cancellation threshold must be between 0 and 1.")

    if not hasattr(eta_model, "predict"):
        raise ValueError("ETA model does not support prediction.")

    if not hasattr(cancel_model, "predict_proba"):
        raise ValueError(
            "Cancellation model does not support probability prediction."
        )

    print("ETA model loaded successfully.")
    print("Cancellation model loaded successfully.")
    print(f"Cancellation threshold: {threshold}")
    print("MODEL GATE: PASSED")


def output_gate():
    print("\n========== OUTPUT GATE ==========")

    eta_model = joblib.load(ETA_MODEL_PATH)
    cancel_model = joblib.load(CANCEL_MODEL_PATH)

    test = pd.read_csv(TEST_PATH)

    target_columns = [
        "delivery_time_min",
        "cancelled",
        "refund_issued",
    ]

    X_test = test.drop(
        columns=target_columns,
        errors="ignore"
    ).head(100).copy()

    numeric_columns = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
    ]

    for col in numeric_columns:
        if col in X_test.columns:
            X_test[col] = pd.to_numeric(
                X_test[col],
                errors="coerce"
            )

    eta_predictions = np.asarray(
        eta_model.predict(X_test),
        dtype=float
    )

    cancel_probabilities = np.asarray(
        cancel_model.predict_proba(X_test)[:, 1],
        dtype=float
    )

    if not np.isfinite(eta_predictions).all():
        raise ValueError("ETA predictions contain NaN or infinity.")

    if not np.isfinite(cancel_probabilities).all():
        raise ValueError(
            "Cancellation probabilities contain NaN or infinity."
        )

    if (eta_predictions <= 0).any():
        raise ValueError("ETA predictions must be positive.")

    if (
        (cancel_probabilities < 0)
        | (cancel_probabilities > 1)
    ).any():
        raise ValueError(
            "Cancellation probabilities must be between 0 and 1."
        )

    print(f"ETA predictions checked: {len(eta_predictions)}")
    print(
        f"Cancellation predictions checked: "
        f"{len(cancel_probabilities)}"
    )
    print("All predictions are finite and within valid ranges.")
    print("OUTPUT GATE: PASSED")


def main():
    try:
        data_quality_gate()
        model_gate()
        output_gate()

        print("\nALL RELEASE GATES PASSED")
        return 0

    except Exception as error:
        print(f"\nRELEASE GATE FAILED: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
