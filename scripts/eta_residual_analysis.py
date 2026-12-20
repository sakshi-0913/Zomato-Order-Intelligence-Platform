
from pathlib import Path
import hashlib

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "eta_pipeline.joblib"
REPORT_DIR = ROOT / "reports"

TEST_PATH = DATA_DIR / "test.csv"

REPORT_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. CHECK REQUIRED FILES
# ============================================================

if not TEST_PATH.exists():
    raise FileNotFoundError(
        f"Test dataset not found: {TEST_PATH}"
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"ETA model not found: {MODEL_PATH}"
    )


# ============================================================
# 3. LOAD TEST DATA AND SAVED MODEL
# ============================================================

test_df = pd.read_csv(TEST_PATH)

# Load the already-trained model.
# Do not retrain or overwrite the model here.
model = joblib.load(MODEL_PATH)

required_columns = [
    "delivery_time_min",
    "city",
    "distance_km"
]

missing_columns = [
    column
    for column in required_columns
    if column not in test_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in test.csv: {missing_columns}"
    )


# ============================================================
# 4. GENERATE TEST PREDICTIONS
# ============================================================

X_test = test_df.drop(
    columns=["delivery_time_min"]
)

y_test = pd.to_numeric(
    test_df["delivery_time_min"],
    errors="coerce"
)

predictions = model.predict(X_test)

if len(predictions) != len(test_df):
    raise ValueError(
        "Prediction count does not match test dataset rows."
    )

results = test_df.copy()

results["actual_delivery_time"] = y_test
results["predicted_delivery_time"] = predictions

# Residual = Actual - Predicted
results["residual"] = (
    results["actual_delivery_time"]
    - results["predicted_delivery_time"]
)

results["distance_km"] = pd.to_numeric(
    results["distance_km"],
    errors="coerce"
)


# ============================================================
# 5. VALID TEST ROWS
# ============================================================

valid = results.dropna(
    subset=[
        "actual_delivery_time",
        "predicted_delivery_time"
    ]
).copy()

if valid.empty:
    raise ValueError(
        "No valid test rows available for residual analysis."
    )


# ============================================================
# 6. OVERALL RESIDUAL METRICS
# ============================================================

overall_rmse = np.sqrt(
    mean_squared_error(
        valid["actual_delivery_time"],
        valid["predicted_delivery_time"]
    )
)

overall_mae = mean_absolute_error(
    valid["actual_delivery_time"],
    valid["predicted_delivery_time"]
)

overall_mean = valid["residual"].mean()
overall_std = valid["residual"].std()

summary = pd.DataFrame([{
    "test_rows": len(valid),
    "overall_rmse": overall_rmse,
    "overall_mae": overall_mae,
    "residual_mean": overall_mean,
    "residual_std": overall_std
}])


# ============================================================
# 7. CITY-WISE RESIDUAL ANALYSIS
# ============================================================

city_rows = []

for city, group in valid.groupby(
    "city",
    dropna=False
):

    rmse = np.sqrt(
        mean_squared_error(
            group["actual_delivery_time"],
            group["predicted_delivery_time"]
        )
    )

    mae = mean_absolute_error(
        group["actual_delivery_time"],
        group["predicted_delivery_time"]
    )

    city_rows.append({
        "city": city,
        "orders": len(group),
        "rmse": rmse,
        "mae": mae,
        "residual_mean": group["residual"].mean(),
        "residual_std": group["residual"].std()
    })

city_report = pd.DataFrame(city_rows)


# ============================================================
# 8. DISTANCE BAND CLASSIFICATION
# ============================================================

def distance_band(distance):

    if pd.isna(distance):
        return "Missing"

    elif distance <= 2:
        return "Short (<=2 km)"

    elif distance <= 5:
        return "Medium (>2 to 5 km)"

    else:
        return "Long (>5 km)"


valid["distance_band"] = (
    valid["distance_km"].apply(distance_band)
)


# ============================================================
# 9. DISTANCE-WISE RESIDUAL ANALYSIS
# ============================================================

distance_rows = []

distance_order = [
    "Short (<=2 km)",
    "Medium (>2 to 5 km)",
    "Long (>5 km)",
    "Missing"
]

for band in distance_order:

    group = valid[
        valid["distance_band"] == band
    ]

    if group.empty:

        distance_rows.append({
            "distance_band": band,
            "orders": 0,
            "rmse": np.nan,
            "mae": np.nan,
            "residual_mean": np.nan,
            "residual_std": np.nan
        })

        continue

    rmse = np.sqrt(
        mean_squared_error(
            group["actual_delivery_time"],
            group["predicted_delivery_time"]
        )
    )

    mae = mean_absolute_error(
        group["actual_delivery_time"],
        group["predicted_delivery_time"]
    )

    distance_rows.append({
        "distance_band": band,
        "orders": len(group),
        "rmse": rmse,
        "mae": mae,
        "residual_mean": group["residual"].mean(),
        "residual_std": group["residual"].std()
    })

distance_report = pd.DataFrame(distance_rows)


# ============================================================
# 10. SAVE CSV REPORTS
# ============================================================

results.to_csv(
    REPORT_DIR / "eta_test_residuals.csv",
    index=False
)

summary.to_csv(
    REPORT_DIR / "eta_residual_summary.csv",
    index=False
)

city_report.to_csv(
    REPORT_DIR / "eta_residual_by_city.csv",
    index=False
)

distance_report.to_csv(
    REPORT_DIR / "eta_residual_by_distance.csv",
    index=False
)


# ============================================================
# 11. MODEL ARTIFACT HASH AND SIZE
# ============================================================

model_hash = hashlib.sha256(
    MODEL_PATH.read_bytes()
).hexdigest()

model_size_bytes = MODEL_PATH.stat().st_size

model_size_mb = (
    model_size_bytes / (1024 * 1024)
)


# ============================================================
# 12. DISTANCE ERROR INTERPRETATION
# ============================================================

available_bands = distance_report[
    (distance_report["orders"] > 0)
    & (
        distance_report["distance_band"].isin([
            "Short (<=2 km)",
            "Medium (>2 to 5 km)",
            "Long (>5 km)"
        ])
    )
]

if len(available_bands) == 3:

    short_rmse = available_bands.iloc[0]["rmse"]
    medium_rmse = available_bands.iloc[1]["rmse"]
    long_rmse = available_bands.iloc[2]["rmse"]

    if short_rmse < medium_rmse < long_rmse:

        distance_interpretation = (
            "RMSE increases consistently across the short, medium, "
            "and long distance bands. This suggests that prediction "
            "errors become larger for longer-distance orders."
        )

    else:

        distance_interpretation = (
            "RMSE does not increase consistently across all three "
            "distance bands. A consistent increase in error with "
            "distance is therefore not established."
        )

else:

    distance_interpretation = (
        "Not all three distance bands contain valid test orders. "
        "A complete comparison across distance bands is not possible."
    )


# ============================================================
# 13. LEAST RELIABLE CITY
# ============================================================

if not city_report.empty:

    least_reliable_city = city_report.loc[
        city_report["rmse"].idxmax()
    ]

    least_reliable_text = (
        f"{least_reliable_city['city']} has the highest city-wise "
        f"RMSE of {least_reliable_city['rmse']:.4f} minutes "
        f"across {int(least_reliable_city['orders'])} orders."
    )

else:

    least_reliable_text = (
        "City-wise reliability could not be determined."
    )


# ============================================================
# 14. GENERATE MARKDOWN REPORT
# ============================================================

report_lines = [

    "# ETA Model Residual Analysis",

    "",

    "## Evaluation Method",

    "- Evaluated the saved final ETA pipeline on the held-out test dataset.",
    "- No model retraining or test-based model selection was performed.",
    "- Residual = Actual delivery time - Predicted delivery time.",
    "- Positive residual indicates underprediction.",
    "- Negative residual indicates overprediction.",

    "",

    "## Overall Test Residual Statistics",

    f"- Test orders evaluated: {len(valid)}",
    f"- Overall RMSE: {overall_rmse:.4f} minutes",
    f"- Overall MAE: {overall_mae:.4f} minutes",
    f"- Mean residual: {overall_mean:.4f} minutes",
    f"- Residual standard deviation: {overall_std:.4f} minutes",

    "",

    "## City-Wise Residual Analysis",

    city_report.to_markdown(index=False),

    "",

    "## Distance-Wise Residual Analysis",

    distance_report.to_markdown(index=False),

    "",

    "## Distance Error Interpretation",

    distance_interpretation,

    "",

    "Missing-distance orders are reported separately and excluded "
    "from the short, medium, and long distance bands.",

    "",

    "## Business Interpretation",

    f"The model's overall MAE is {overall_mae:.2f} minutes. "
    "This means the average absolute difference between actual "
    "and predicted delivery time is approximately "
    f"{overall_mae:.2f} minutes on this test dataset.",

    "",

    "## Least Reliable Segment",

    least_reliable_text,

    "",

    "## Limitations",

    "- These results describe one held-out test dataset and may not represent future orders.",
    "- Segment-level metrics can be less stable when a segment contains fewer orders.",
    "- Orders with missing distance have substantially different uncertainty and should be monitored separately.",

    "",

    "## Saved Model Artifact",

    "- Path: `models/eta_pipeline.joblib`",
    f"- Size: {model_size_bytes:,} bytes ({model_size_mb:.4f} MB)",
    f"- SHA-256: `{model_hash}`",
    "- Only load model artifacts from trusted sources.",

    "",

    "## Output Files",

    "- `eta_test_residuals.csv`",
    "- `eta_residual_summary.csv`",
    "- `eta_residual_by_city.csv`",
    "- `eta_residual_by_distance.csv`"

]


report_path = (
    REPORT_DIR / "partB_eta_residual_analysis.md"
)

report_path.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)


# ============================================================
# 15. PRINT RESULTS
# ============================================================

print("\nETA RESIDUAL ANALYSIS COMPLETED")
print("--------------------------------")

print(f"Test orders evaluated: {len(valid)}")
print(f"Overall RMSE: {overall_rmse:.4f}")
print(f"Overall MAE: {overall_mae:.4f}")
print(f"Residual mean: {overall_mean:.4f}")
print(f"Residual std: {overall_std:.4f}")

print("\nCITY-WISE RESULTS")
print(city_report.to_string(index=False))

print("\nDISTANCE-WISE RESULTS")
print(distance_report.to_string(index=False))

print("\nDISTANCE INTERPRETATION")
print(distance_interpretation)

print("\nLEAST RELIABLE CITY")
print(least_reliable_text)

print("\nMODEL ARTIFACT")
print(f"Size: {model_size_bytes:,} bytes")
print(f"Size: {model_size_mb:.4f} MB")
print(f"SHA-256: {model_hash}")

print(f"\nReport saved: {report_path}")
