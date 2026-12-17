import pandas as pd
from pathlib import Path

# Step 1: Load training and testing datasets
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

# Step 2: Calculate IQR fences using TRAINING data only
q1 = train_df["order_value_inr"].quantile(0.25)
q3 = train_df["order_value_inr"].quantile(0.75)

iqr = q3 - q1

lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr

print("OUTLIER DETECTION")
print("-----------------")
print("Q1:", q1)
print("Q3:", q3)
print("IQR:", iqr)
print("Lower fence:", lower_fence)
print("Upper fence:", upper_fence)

# Step 3: Apply the SAME training fences to both datasets
train_df["is_value_outlier"] = (
    (train_df["order_value_inr"] < lower_fence)
    | (train_df["order_value_inr"] > upper_fence)
).astype(int)

test_df["is_value_outlier"] = (
    (test_df["order_value_inr"] < lower_fence)
    | (test_df["order_value_inr"] > upper_fence)
).astype(int)

# Step 4: Count outliers
train_outliers = int(train_df["is_value_outlier"].sum())
test_outliers = int(test_df["is_value_outlier"].sum())

print("\nTraining outliers:", train_outliers)
print("Testing outliers:", test_outliers)

# Step 5: Save updated datasets
train_df.to_csv("data/train.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

# Step 6: Append results to audit report
report_path = Path("reports/partA_data_audit.md")

with report_path.open("a", encoding="utf-8") as file:
    file.write("\n\n## Outlier Detection\n\n")
    file.write("| Dataset | Rows | Missing Cells | Outliers |\n")
    file.write("|---|---:|---:|---:|\n")
    file.write(
        f"| Training | {len(train_df)} | "
        f"{train_df.isna().sum().sum()} | {train_outliers} |\n"
    )
    file.write(
        f"| Testing | {len(test_df)} | "
        f"{test_df.isna().sum().sum()} | {test_outliers} |\n"
    )

print("\nOutlier detection completed successfully!")
