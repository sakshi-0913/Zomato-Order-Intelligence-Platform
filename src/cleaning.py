import pandas as pd
import numpy as np
from pathlib import Path


def clean_orders(df):

    df = df.copy()

    # Audit report path
    report_path = Path("reports/partA_data_audit.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # Columns used for missing-value audit
    audit_columns = ["distance_km", "prep_time_min", "rider_load", "weather"]

    # Start a fresh audit report
    with open(report_path, "w", encoding="utf-8") as file:
        file.write("# Part A – Data Cleaning Audit\n\n")
        file.write("| Cleaning Step | Rows Remaining | Missing Cells |\n")
        file.write("|---|---:|---:|\n")

    def log_audit(step_name, data):
        row_count = len(data)
        missing_count = data[audit_columns].isna().sum().sum()

        with open(report_path, "a", encoding="utf-8") as file:
            file.write(f"| {step_name} | {row_count} | {missing_count} |\n")

        print(f"{step_name}: Rows = {row_count}, " f"Missing cells = {missing_count}")

    # STEP 1: Remove exact duplicate rows
    df = df.drop_duplicates().copy()

    log_audit("Step 1 - Remove duplicates", df)

    # STEP 2: Standardize strings
    string_columns = df.select_dtypes(include=["object", "string"]).columns

    for column in string_columns:
        df[column] = df[column].apply(
            lambda value: value.strip() if isinstance(value, str) else value
        )

    # Standardize city names
    df["city"] = df["city"].str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})

    # Convert text NA in weather into actual missing values
    df["weather"] = df["weather"].replace("NA", np.nan)

    log_audit("Step 2 - Standardize strings", df)

    # STEP 3: Convert data types

    # Convert order value such as INR 1,240 into numeric 1240.0
    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype("string")
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )

    df["order_value_inr"] = pd.to_numeric(df["order_value_inr"], errors="coerce")

    # Parse the two supported timestamp formats separately
    timestamps = df["order_ts"].astype("string").str.strip()

    parsed_format_1 = pd.to_datetime(
        timestamps, format="%Y-%m-%d %H:%M", errors="coerce"
    )

    parsed_format_2 = pd.to_datetime(
        timestamps, format="%d/%m/%Y %H:%M", errors="coerce"
    )

    df["order_ts"] = parsed_format_1.fillna(parsed_format_2)

    log_audit("Step 3 - Convert data types", df)

    # STEP 4: Remove impossible records

    df = df[
        (df["items"] >= 1) & (df["distance_km"].isna() | (df["distance_km"] > 0))
    ].copy()

    log_audit("Step 4 - Remove impossible records", df)

    return df
