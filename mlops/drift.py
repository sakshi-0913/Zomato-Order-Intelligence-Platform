import numpy as np
import pandas as pd

from scipy.stats import ks_2samp
from pathlib import Path
# Numeric features to monitor for drift
NUMERIC_COLUMNS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

# PSI thresholds
PSI_THRESHOLD = 0.20
def clean_numeric(series):
    """Convert values to numeric and ignore missing values."""
    values = pd.to_numeric(series, errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).dropna()
def calculate_psi(reference, current, bins=10):
    """Calculate PSI while including all shifted values."""

    reference = clean_numeric(reference)
    current = clean_numeric(current)

    if len(reference) == 0 or len(current) == 0:
        return np.nan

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
        reference,
        bins=breakpoints
    )

    current_counts, _ = np.histogram(
        current,
        bins=breakpoints
    )

    epsilon = 0.0001

    reference_pct = np.clip(
        reference_counts / len(reference),
        epsilon,
        None
    )

    current_pct = np.clip(
        current_counts / len(current),
        epsilon,
        None
    )

    reference_pct /= reference_pct.sum()
    current_pct /= current_pct.sum()

    psi = np.sum(
        (current_pct - reference_pct)
        * np.log(current_pct / reference_pct)
    )

    return float(psi)
def calculate_ks(reference, current):
    """Calculate KS statistic and p-value."""
    reference = clean_numeric(reference)
    current = clean_numeric(current)

    if len(reference) == 0 or len(current) == 0:
        return np.nan, np.nan

    result = ks_2samp(reference, current)

    return float(result.statistic), float(result.pvalue)
def detect_numeric_drift(reference_df, current_df):
    results = []

    for column in NUMERIC_COLUMNS:
        if column not in reference_df.columns or column not in current_df.columns:
            continue

        reference = clean_numeric(reference_df[column])
        current = clean_numeric(current_df[column])

        ks_stat, p_value = calculate_ks(reference, current)
        psi = calculate_psi(reference, current)

        results.append({
            "feature": column,
            "reference_count": len(reference),
            "current_count": len(current),
            "ks_statistic": ks_stat,
            "ks_p_value": p_value,
            "psi": psi,
            "drift_detected": (
                (p_value < 0.05 if not np.isnan(p_value) else False)
                or (psi >= PSI_THRESHOLD if not np.isnan(psi) else False)
            ),
            "model_usage": (
                "Not used by model"
                if column in ["prep_time_min", "rider_load"]
                else "Used by model"
            )
        })
    # Categorical drift monitoring for weather
    if "weather" in reference_df.columns and "weather" in current_df.columns:
        reference_weather = reference_df["weather"].fillna("Missing").astype(str)
        current_weather = current_df["weather"].fillna("Missing").astype(str)

        categories = sorted(set(reference_weather) | set(current_weather))

        reference_counts = reference_weather.value_counts().reindex(categories, fill_value=0)
        current_counts = current_weather.value_counts().reindex(categories, fill_value=0)

        epsilon = 0.0001
        reference_pct = np.clip(reference_counts / len(reference_weather), epsilon, None)
        current_pct = np.clip(current_counts / len(current_weather), epsilon, None)

        weather_psi = float(
            np.sum((current_pct - reference_pct) * np.log(current_pct / reference_pct))
        )

        results.append({
            "feature": "weather",
            "reference_count": len(reference_weather),
            "current_count": len(current_weather),
            "ks_statistic": np.nan,
            "ks_p_value": np.nan,
            "psi": weather_psi,
            "drift_detected": weather_psi >= PSI_THRESHOLD,
            "model_usage": "Not used by model"
        })
    return pd.DataFrame(results)