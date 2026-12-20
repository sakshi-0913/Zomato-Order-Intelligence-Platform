
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd


DATA_PATH = ROOT / "data" / "test.csv"
MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
OUTPUT_PATH = ROOT / "reports" / "partE_fairness_by_city.csv"
SUMMARY_PATH = ROOT / "reports" / "partE_fairness_summary.md"


def safe_divide(numerator, denominator):
    if denominator == 0:
        return np.nan
    return numerator / denominator


def main():
    # 1. Load test data
    df = pd.read_csv(DATA_PATH)

    # 2. Load model and selected threshold
    model = joblib.load(MODEL_PATH)
    threshold_data = pd.read_json(THRESHOLD_PATH, typ="series")
    threshold = float(threshold_data["threshold"])

    # 3. Prepare model inputs
    target_columns = [
        "delivery_time_min",
        "cancelled",
        "refund_issued"
    ]

    X = df.drop(columns=target_columns)
    y_true = df["cancelled"].astype(int).to_numpy()

    # 4. Generate cancellation probabilities and predictions
    probabilities = model.predict_proba(X)[:, 1]

    if np.isnan(probabilities).any():
        raise ValueError("NaN probabilities detected.")

    y_pred = (probabilities >= threshold).astype(int)

    # 5. Calculate metrics city-wise
    results = []

    for city in sorted(df["city"].dropna().unique()):
        mask = df["city"].to_numpy() == city

        actual = y_true[mask]
        predicted = y_pred[mask]

        tp = int(((actual == 1) & (predicted == 1)).sum())
        fp = int(((actual == 0) & (predicted == 1)).sum())
        tn = int(((actual == 0) & (predicted == 0)).sum())
        fn = int(((actual == 1) & (predicted == 0)).sum())

        total = len(actual)
        actual_positives = tp + fn
        actual_negatives = tn + fp
        predicted_positives = tp + fp

        selection_rate = safe_divide(predicted_positives, total)
        tpr = safe_divide(tp, actual_positives)
        fpr = safe_divide(fp, actual_negatives)
        precision = safe_divide(tp, predicted_positives)

        results.append({
            "city": city,
            "total_orders": total,
            "actual_cancelled": actual_positives,
            "predicted_cancelled": predicted_positives,
            "true_positive": tp,
            "false_positive": fp,
            "true_negative": tn,
            "false_negative": fn,
            "selection_rate": selection_rate,
            "TPR": tpr,
            "FPR": fpr,
            "precision": precision
        })

    fairness_df = pd.DataFrame(results)

    # 6. Calculate group fairness differences
    dp_difference = (
        fairness_df["selection_rate"].max()
        - fairness_df["selection_rate"].min()
    )

    equal_opportunity_difference = (
        fairness_df["TPR"].max()
        - fairness_df["TPR"].min()
    )

    selection_ratio = safe_divide(
        fairness_df["selection_rate"].min(),
        fairness_df["selection_rate"].max()
    )

    # 7. Save detailed city-wise results
    fairness_df.to_csv(OUTPUT_PATH, index=False)


    # 8. Save fairness summary

    # Create Markdown table without requiring tabulate
    headers = fairness_df.columns.tolist()

    fairness_table = (
        "| " + " | ".join(headers) + " |\n"
        + "| " + " | ".join(["---"] * len(headers)) + " |\n"
    )

    for row in fairness_df.itertuples(index=False, name=None):
        values = [
            f"{value:.4f}" if isinstance(value, (float, np.floating))
            else str(value)
            for value in row
        ]
        fairness_table += "| " + " | ".join(values) + " |\n"

    summary = f"""# Part E – Fairness Evaluation

## Evaluation Configuration

- Model: XGBoost
- Dataset: data/test.csv
- Test orders: {len(df)}
- Decision threshold: {threshold}
- Predicted cancellations: {int(y_pred.sum())}

## City-wise Fairness Metrics

{fairness_table}

## Group Fairness Metrics

| Metric | Value |
|---|---:|
| Demographic parity difference | {dp_difference:.4f} |
| Equal opportunity difference | {equal_opportunity_difference:.4f} |
| Selection ratio | {selection_ratio:.4f} |

## Metric Definitions

- Selection rate: Predicted cancellations divided by total orders.
- TPR: Correctly predicted cancellations divided by actual cancellations.
- FPR: Incorrectly predicted cancellations divided by actual non-cancellations.
- Precision: Correctly predicted cancellations divided by all predicted cancellations.
- Demographic parity difference: Maximum minus minimum city selection rate.
- Equal opportunity difference: Maximum minus minimum city TPR.
- Selection ratio: Minimum city selection rate divided by maximum city selection rate.

## Interpretation

These metrics describe differences in model outcomes across cities.
They do not by themselves establish that the model is fair or unfair.
Small differences in actual cancellation counts should be considered
when interpreting city-wise TPR and precision.
"""

    SUMMARY_PATH.write_text(summary, encoding="utf-8")
    print("\nCITY-WISE FAIRNESS RESULTS")
    print(fairness_df.to_string(index=False))

    print("\nGROUP FAIRNESS METRICS")
    print(f"Demographic parity difference: {dp_difference:.4f}")
    print(f"Equal opportunity difference: {equal_opportunity_difference:.4f}")
    print(f"Selection ratio: {selection_ratio:.4f}")

    print("\nFiles saved:")
    print(OUTPUT_PATH)
    print(SUMMARY_PATH)


if __name__ == "__main__":
    main()
