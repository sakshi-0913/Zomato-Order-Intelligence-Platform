
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlops.drift import (
    NUMERIC_COLUMNS,
    PSI_THRESHOLD,
    calculate_ks,
    calculate_psi,
)


TEST_PATH = ROOT / "data" / "test.csv"
SHIFTED_PATH = ROOT / "data" / "test_shifted.csv"
RESULTS_PATH = ROOT / "reports" / "partE_drift_experiment_results.csv"

RANDOM_SEED = 42


def calculate_numeric_bin_counts(reference, current, bins=10):
    """Return exact reference and current counts in reference-based PSI bins."""

    reference = pd.to_numeric(
        reference, errors="coerce"
    ).replace([np.inf, -np.inf], np.nan).dropna()

    current = pd.to_numeric(
        current, errors="coerce"
    ).replace([np.inf, -np.inf], np.nan).dropna()

    if len(reference) == 0 or len(current) == 0:
        return {}

    quantiles = np.quantile(
        reference,
        np.linspace(0, 1, bins + 1)
    )

    internal_breakpoints = np.unique(quantiles[1:-1])

    breakpoints = np.concatenate((
        [-np.inf],
        internal_breakpoints,
        [np.inf]
    ))

    reference_counts, _ = np.histogram(
        reference, bins=breakpoints
    )

    current_counts, _ = np.histogram(
        current, bins=breakpoints
    )

    return {
        f"bin_{index + 1}": {
            "lower": (
                None if np.isneginf(breakpoints[index])
                else float(breakpoints[index])
            ),
            "upper": (
                None if np.isposinf(breakpoints[index + 1])
                else float(breakpoints[index + 1])
            ),
            "reference_count": int(reference_counts[index]),
            "current_count": int(current_counts[index]),
        }
        for index in range(len(reference_counts))
    }



def create_shifted_dataset(test):
    """Increase distance by 4 km and set heavy_rain to exactly 25%."""

    shifted = test.copy()

    # Shift every non-missing distance value by 4 km.
    shifted["distance_km"] = (
        pd.to_numeric(shifted["distance_km"], errors="coerce") + 4
    )

    # Calculate exactly 25% of all rows.
    target_count = int(round(len(shifted) * 0.25))

    rng = np.random.default_rng(RANDOM_SEED)

    selected_indices = rng.choice(
        shifted.index.to_numpy(),
        size=target_count,
        replace=False
    )

    # First remove existing heavy_rain labels from all rows.
    existing_heavy = shifted["weather"].eq("heavy_rain")

    shifted.loc[existing_heavy, "weather"] = "rain"

    # Assign heavy_rain to exactly the selected rows.
    shifted.loc[selected_indices, "weather"] = "heavy_rain"

    return shifted


def run_experiment(reference, current, scenario):
    results = []

    # Numeric drift: six monitored features.
    for column in NUMERIC_COLUMNS:

        reference_values = reference[column]
        current_values = current[column]

        ks_statistic, ks_p_value = calculate_ks(
            reference_values,
            current_values
        )

        psi = calculate_psi(
            reference_values,
            current_values
        )

        bin_counts = calculate_numeric_bin_counts(
            reference_values,
            current_values
        )

        drift_detected = (
            (not np.isnan(ks_p_value) and ks_p_value < 0.05)
            or (not np.isnan(psi) and psi >= PSI_THRESHOLD)
        )

        results.append({
            "scenario": scenario,
            "feature": column,
            "reference_count": int(
                pd.to_numeric(reference_values, errors="coerce").notna().sum()
            ),
            "current_count": int(
                pd.to_numeric(current_values, errors="coerce").notna().sum()
            ),
            "ks_statistic": ks_statistic,
            "ks_p_value": ks_p_value,
            "psi": psi,
            "drift_detected": drift_detected,
            "psi_bin_counts": json.dumps(bin_counts),
        })

    # Categorical PSI: weather.
    reference_weather = reference["weather"].fillna("Missing").astype(str)
    current_weather = current["weather"].fillna("Missing").astype(str)

    categories = sorted(
        set(reference_weather) | set(current_weather)
    )

    reference_counts = (
        reference_weather.value_counts()
        .reindex(categories, fill_value=0)
    )

    current_counts = (
        current_weather.value_counts()
        .reindex(categories, fill_value=0)
    )

    epsilon = 0.0001

    reference_pct = np.clip(
        reference_counts / len(reference_weather),
        epsilon,
        None
    )

    current_pct = np.clip(
        current_counts / len(current_weather),
        epsilon,
        None
    )

    reference_pct /= reference_pct.sum()
    current_pct /= current_pct.sum()

    weather_psi = float(
        np.sum(
            (current_pct - reference_pct)
            * np.log(current_pct / reference_pct)
        )
    )

    weather_bin_counts = {
        category: {
            "reference_count": int(reference_counts[category]),
            "current_count": int(current_counts[category]),
        }
        for category in categories
    }

    results.append({
        "scenario": scenario,
        "feature": "weather",
        "reference_count": len(reference_weather),
        "current_count": len(current_weather),
        "ks_statistic": np.nan,
        "ks_p_value": np.nan,
        "psi": weather_psi,
        "drift_detected": weather_psi >= PSI_THRESHOLD,
        "psi_bin_counts": json.dumps(weather_bin_counts),
    })

    return results



def main():
    if not TEST_PATH.exists():
        raise FileNotFoundError("data/test.csv was not found.")

    train_path = ROOT / "data" / "train.csv"

    if not train_path.exists():
        raise FileNotFoundError("data/train.csv was not found.")

    # Training data is the reference dataset.
    reference = pd.read_csv(train_path)

    # Original test data is the current dataset.
    test = pd.read_csv(TEST_PATH)

    # Create shifted data from a copy of the test dataset.
    shifted = create_shifted_dataset(test)

    # Save a separate shifted dataset.
    shifted.to_csv(SHIFTED_PATH, index=False)

    heavy_rain_count = int(
        (shifted["weather"] == "heavy_rain").sum()
    )

    heavy_rain_share = heavy_rain_count / len(shifted)

    print("========== SHIFTED DATASET ==========")
    print(f"Total rows: {len(shifted)}")
    print(f"Heavy-rain rows: {heavy_rain_count}")
    print(f"Heavy-rain share: {heavy_rain_share:.4%}")

    print(
        "Distance shift: +4 km for every non-missing distance value."
    )

    if heavy_rain_count != round(len(shifted) * 0.25):
        raise ValueError("Heavy-rain share is not exactly 25%.")

    print("\n========== DRIFT EXPERIMENT ==========")

    # Baseline: training data vs original test data.
    baseline_results = run_experiment(
        reference,
        test,
        "baseline"
    )

    # Shifted: training data vs shifted test data.
    shifted_results = run_experiment(
        reference,
        shifted,
        "shifted"
    )

    results = pd.DataFrame(
        baseline_results + shifted_results
    )

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(RESULTS_PATH, index=False)

    print(results[
        ["scenario", "feature", "ks_p_value", "psi", "drift_detected"]
    ].to_string(index=False))

    print(f"\nShifted dataset saved: {SHIFTED_PATH}")
    print(f"Experiment results saved: {RESULTS_PATH}")
    print("\nDRIFT EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
