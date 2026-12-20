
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

    # 1. Required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in train.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing training columns: {missing_columns}")

    if train.empty or test.empty:
        raise ValueError("Training or test dataset is empty.")

    # 2. Duplicate checks
    if train["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs in training data.")

    if test["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs in test data.")

    # 3. Binary cancellation target
    if not set(train["cancelled"].unique()).issubset({0, 1}):
        raise ValueError("Cancellation target must contain only 0 and 1.")

    if train["cancelled"].nunique() != 2:
        raise ValueError("Both cancellation classes must be present.")

    # 4. Minority class share
    class_share = train["cancelled"].value_counts(normalize=True)
    minority_share = class_share.min()

    if minority_share < 0.05:
        raise ValueError(
            f"Minority-class share below 5%: {minority_share:.4f}"
        )

    # 5. Load saved pipelines
    eta_model = joblib.load(ETA_MODEL_PATH)
    cancel_model = joblib.load(CANCEL_MODEL_PATH)

    # Remove target and post-outcome columns
    X_train = train.drop(
        columns=["delivery_time_min", "cancelled", "refund_issued"],
        errors="ignore"
    )

    # 6. Verify imputation and transformed feature quality
    expected_features = {
        "ETA": 30,
        "Cancellation": 35
    }

    models = {
        "ETA": eta_model,
        "Cancellation": cancel_model
    }

    for name, pipeline in models.items():

        engineered = pipeline.named_steps[
            "feature_engineering"
        ].transform(X_train)

        transformed = pipeline.named_steps[
            "preprocessing"
        ].transform(engineered)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        transformed = np.asarray(transformed)

        # No missing or infinite values
        if not np.isfinite(transformed).all():
            raise ValueError(
                f"{name}: Missing or infinite values after imputation."
            )

        # Exact transformed feature count
        actual_features = transformed.shape[1]
        expected = expected_features[name]

        if actual_features != expected:
            raise ValueError(
                f"{name}: Expected {expected} features, "
                f"found {actual_features}."
            )

        # No constant features
        constant_features = np.where(
            np.ptp(transformed, axis=0) == 0
        )[0]

        if len(constant_features) > 0:
            raise ValueError(
                f"{name}: Constant features found: "
                f"{constant_features.tolist()}"
            )

        print(
            f"{name}: {actual_features} features, "
            f"zero missing values, no constant features."
        )

    print(f"Training rows: {len(train)}")
    print(f"Test rows: {len(test)}")
    print(f"Cancellation minority share: {minority_share:.4f}")

    print("DATA QUALITY GATE: PASSED")



def model_gate():
    print("\n========== MODEL GATE ==========")

    from sklearn.metrics import (
        mean_squared_error,
        average_precision_score
    )

    # 1. Check model files
    for path in [
        ETA_MODEL_PATH,
        CANCEL_MODEL_PATH,
        THRESHOLD_PATH
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing artifact: {path.name}"
            )

    eta_model = joblib.load(ETA_MODEL_PATH)
    cancel_model = joblib.load(CANCEL_MODEL_PATH)

    with open(THRESHOLD_PATH, "r") as file:
        threshold_info = json.load(file)

    threshold = float(threshold_info["threshold"])

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid cancellation threshold.")

    # 2. Load datasets
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    # 3. ETA model evaluation
    X_eta = test.drop(
        columns=[
            "delivery_time_min",
            "cancelled",
            "refund_issued"
        ],
        errors="ignore"
    )

    y_eta = test["delivery_time_min"]

    eta_predictions = eta_model.predict(X_eta)

    baseline_prediction = train[
        "delivery_time_min"
    ].mean()

    baseline_rmse = np.sqrt(
        mean_squared_error(
            y_eta,
            np.full(len(y_eta), baseline_prediction)
        )
    )

    eta_rmse = np.sqrt(
        mean_squared_error(y_eta, eta_predictions)
    )

    eta_improvement = (
        (baseline_rmse - eta_rmse) / baseline_rmse
    )

    print(f"ETA baseline RMSE: {baseline_rmse:.4f}")
    print(f"ETA model RMSE: {eta_rmse:.4f}")
    print(f"ETA improvement: {eta_improvement:.2%}")

    if eta_improvement < 0.30:
        raise ValueError(
            "ETA model failed the 30% improvement requirement."
        )

    # 4. Cancellation model evaluation
    X_cancel = test.drop(
        columns=[
            "delivery_time_min",
            "cancelled",
            "refund_issued"
        ],
        errors="ignore"
    )

    y_cancel = test["cancelled"]

    cancel_probabilities = cancel_model.predict_proba(
        X_cancel
    )[:, 1]

    if not np.isfinite(cancel_probabilities).all():
        raise ValueError(
            "Cancellation probabilities contain NaN or infinity."
        )

    cancel_pr_auc = average_precision_score(
        y_cancel,
        cancel_probabilities
    )

    positive_rate = y_cancel.mean()
    required_pr_auc = 2 * positive_rate

    print(f"Cancellation PR-AUC: {cancel_pr_auc:.4f}")
    print(f"Positive class rate: {positive_rate:.4f}")
    print(f"Required PR-AUC: {required_pr_auc:.4f}")

    if cancel_pr_auc < required_pr_auc:
        raise ValueError(
            "Cancellation model failed the PR-AUC requirement."
        )

    print(f"Saved threshold: {threshold:.4f}")

    print("MODEL GATE: PASSED")



def output_gate():
    print("\n========== OUTPUT GATE ==========")

    eta_model = joblib.load(ETA_MODEL_PATH)
    cancel_model = joblib.load(CANCEL_MODEL_PATH)

    test = pd.read_csv(TEST_PATH)

    # Prepare input data
    X = test.drop(
        columns=[
            "delivery_time_min",
            "cancelled",
            "refund_issued"
        ],
        errors="ignore"
    )

    # 1. ETA predictions
    eta_predictions = eta_model.predict(X)

    if not np.isfinite(eta_predictions).all():
        raise ValueError("ETA predictions contain invalid values.")

    if not (eta_predictions > 0).all():
        raise ValueError("ETA predictions must all be positive.")

    print(
        f"ETA predictions: {len(eta_predictions)} "
        "| All predictions positive."
    )

    # 2. Cancellation probabilities
    cancel_probabilities = cancel_model.predict_proba(X)[:, 1]

    if not np.isfinite(cancel_probabilities).all():
        raise ValueError("Invalid cancellation probabilities.")

    if not (
        (cancel_probabilities >= 0) &
        (cancel_probabilities <= 1)
    ).all():
        raise ValueError("Probabilities must be between 0 and 1.")

    # 3. Cancellation labels
    with open(THRESHOLD_PATH, "r") as file:
        threshold_info = json.load(file)

    threshold = float(threshold_info["threshold"])

    cancel_labels = (
        cancel_probabilities >= threshold
    ).astype(int)

    if not set(np.unique(cancel_labels)).issubset({0, 1}):
        raise ValueError("Cancellation labels must be 0 or 1.")

    print(
        f"Cancellation predictions: {len(cancel_labels)} "
        "| Labels restricted to 0 and 1."
    )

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
