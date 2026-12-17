import pandas as pd
import numpy as np
from pathlib import Path

# ==================================================
# PART A - EXPLORATORY DATA ANALYSIS
# ==================================================

# --------------------------------------------------
# 1. LOAD IMPUTED TRAINING DATA
# --------------------------------------------------

train_path = Path("data/train_imputed.csv")
raw_path = Path("data/orders.csv")
report_path = Path("reports/partA_eda.md")

if not train_path.exists():
    raise FileNotFoundError(
        "data/train_imputed.csv not found. " "Run the Part A imputation script first."
    )

if not raw_path.exists():
    raise FileNotFoundError("data/orders.csv not found.")

Path("reports").mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv(train_path)

raw_orders = pd.read_csv(raw_path, keep_default_na=False, na_values=[""])
raw_orders = raw_orders.drop_duplicates().copy()

required_columns = [
    "delivery_time_min",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "items",
    "order_ts",
]

missing_columns = [col for col in required_columns if col not in train_df.columns]

if missing_columns:
    raise ValueError(f"Missing training columns: {missing_columns}")

# --------------------------------------------------
# 2. VALIDATE NUMERIC COLUMNS
# --------------------------------------------------

numeric_columns = [
    "delivery_time_min",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "items",
]

for col in numeric_columns:
    train_df[col] = pd.to_numeric(train_df[col], errors="coerce")

if train_df[numeric_columns].isna().any().any():
    raise ValueError(
        "Missing or invalid numeric values found " "in imputed training data."
    )

# --------------------------------------------------
# 3. SKEWNESS BEFORE AND AFTER LOG1P
# --------------------------------------------------

skewness_results = []

for col in ["delivery_time_min", "order_value_inr"]:

    if (train_df[col] < 0).any():
        raise ValueError(f"Negative values found in {col}. " "Cannot apply log1p.")

    skew_before = train_df[col].skew()

    log_values = np.log1p(train_df[col])

    skew_after = log_values.skew()

    skewness_results.append(
        {
            "Feature": col,
            "Skewness Before": skew_before,
            "Skewness After Log1p": skew_after,
        }
    )

skewness_table = pd.DataFrame(skewness_results)

# --------------------------------------------------
# 4. TOP 3 FEATURES CORRELATED WITH DELIVERY TIME
# --------------------------------------------------

numeric_df = train_df.select_dtypes(include=np.number)

correlation_values = (
    numeric_df.corr()["delivery_time_min"].drop("delivery_time_min").dropna()
)

top3 = correlation_values.reindex(
    correlation_values.abs().sort_values(ascending=False).head(3).index
)

correlation_table = pd.DataFrame({"Feature": top3.index, "Correlation": top3.values})

# --------------------------------------------------
# 5. DATA QUALITY AUDIT
# --------------------------------------------------

# ACCURACY
# Count records with impossible item counts
# or negative distances.

items_numeric = pd.to_numeric(raw_orders["items"], errors="coerce")

distance_numeric = pd.to_numeric(raw_orders["distance_km"], errors="coerce")

accuracy_issue = (items_numeric == 0) | (distance_numeric < 0)

accuracy_count = int(accuracy_issue.sum())

# COMPLETENESS
# Count affected records and missing cells separately
# in the four required audit columns.

audit_columns = ["distance_km", "prep_time_min", "rider_load", "weather"]

raw_audit = raw_orders[audit_columns].copy()

for col in audit_columns:
    raw_audit[col] = raw_audit[col].astype(str).str.strip().replace(["NA", ""], np.nan)

completeness_count = int(raw_audit.isna().any(axis=1).sum())

missing_cell_count = int(raw_audit.isna().sum().sum())

# CONSISTENCY
# City formatting issues.

city_values = raw_orders["city"].astype(str).str.strip()

city_issue = city_values.ne(city_values.str.title()) | city_values.str.lower().eq(
    "bangalore"
)

# Order value formatting and validity.

value_text = (
    raw_orders["order_value_inr"]
    .astype(str)
    .str.replace("INR", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)

value_numeric = pd.to_numeric(value_text, errors="coerce")

value_issue = value_numeric.isna()

# Parse all supported timestamp formats.
# This accepts timestamps with or without seconds.


def parse_supported_timestamps(series):

    text = series.astype(str).str.strip()

    formats = [
        "%Y-%m-%d %H:%M",
        "%d/%m/%Y %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
    ]

    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")

    for fmt in formats:

        current = pd.to_datetime(text, format=fmt, errors="coerce")

        parsed = parsed.fillna(current)

    return parsed


raw_timestamps = parse_supported_timestamps(raw_orders["order_ts"])

timestamp_issue = raw_timestamps.isna()

# Count unique records with at least one issue.

consistency_count = int((city_issue | value_issue | timestamp_issue).sum())

# TIMELINESS
# Check whether cleaned training timestamps fall
# within the required date range.

timestamps = parse_supported_timestamps(train_df["order_ts"])

start_date = pd.Timestamp("2026-01-01 00:00:00")

end_date = pd.Timestamp("2026-04-30 23:59:59")

invalid_timestamps = (
    timestamps.isna() | (timestamps < start_date) | (timestamps > end_date)
)

timeliness_count = int(invalid_timestamps.sum())

# --------------------------------------------------
# 6. CREATE DATA QUALITY TABLE
# --------------------------------------------------

quality_data = [
    [
        "Accuracy",
        "Impossible item counts and negative distances",
        accuracy_count,
        "Step 4 - Remove impossible records",
    ],
    [
        "Completeness",
        "Records with at least one missing audited value",
        completeness_count,
        "Step 2 - Standardize strings",
    ],
    [
        "Consistency",
        "Inconsistent city names, invalid order values, "
        "or invalid timestamp formats",
        consistency_count,
        "Step 2 and Step 3",
    ],
    [
        "Timeliness",
        "Timestamps outside the required date window",
        timeliness_count,
        "Step 3 - Convert data types and validate dates",
    ],
]

quality_table = pd.DataFrame(
    quality_data, columns=["Dimension", "Defect", "Affected Records", "Cleaning Step"]
)

# --------------------------------------------------
# 7. SAVE EDA REPORT
# --------------------------------------------------

with open(report_path, "w", encoding="utf-8") as file:

    file.write("# Part A - Exploratory Data Analysis\n\n")

    file.write(f"Training records analysed: {len(train_df)}\n\n")

    # Skewness

    file.write("## 1. Skewness Analysis\n\n")

    file.write("| Feature | Skewness Before | " "Skewness After Log1p |\n")

    file.write("|---|---:|---:|\n")

    for _, row in skewness_table.iterrows():

        file.write(
            f"| {row['Feature']} "
            f"| {row['Skewness Before']:.6f} "
            f"| {row['Skewness After Log1p']:.6f} |\n"
        )

    # Correlations

    file.write("\n## 2. Top 3 Features Correlated " "with Delivery Time\n\n")

    file.write("| Feature | Correlation |\n")

    file.write("|---|---:|\n")

    for _, row in correlation_table.iterrows():

        file.write(f"| {row['Feature']} " f"| {row['Correlation']:.6f} |\n")

    # Data quality

    file.write("\n## 3. Data Quality Audit\n\n")

    file.write("| Dimension | Defect | Affected Records | " "Cleaning Step |\n")

    file.write("|---|---|---:|---|\n")

    for _, row in quality_table.iterrows():

        file.write(
            f"| {row['Dimension']} "
            f"| {row['Defect']} "
            f"| {row['Affected Records']} "
            f"| {row['Cleaning Step']} |\n"
        )

    file.write("\n## 4. Completeness Details\n\n")

    file.write(f"- Records with missing audited values: " f"{completeness_count}\n")

    file.write(f"- Total missing cells in audited columns: " f"{missing_cell_count}\n")

    file.write("\n## 5. EDA Interpretation\n\n")

    file.write(
        "- Log1p transformation was applied to "
        "delivery_time_min and order_value_inr.\n"
    )

    file.write(
        "- Correlation values indicate the strength "
        "and direction of the linear relationship "
        "with delivery time.\n"
    )

    file.write("- Correlation does not establish causation.\n")

    file.write(
        "- EDA calculations were performed using "
        "the imputed training dataset only.\n"
    )

# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\nEDA completed successfully!")

print("\nTraining records analysed:")
print(len(train_df))

print("\nSkewness Analysis:")
print(skewness_table.to_string(index=False))

print("\nTop 3 Correlations:")
print(correlation_table.to_string(index=False))

print("\nData Quality Audit:")
print(quality_table.to_string(index=False))

print("\nCompleteness Details:")
print("Affected records:", completeness_count)
print("Missing cells:", missing_cell_count)

print("\nTimeliness invalid records:")
print(timeliness_count)

print(f"\nReport saved: {report_path}")
