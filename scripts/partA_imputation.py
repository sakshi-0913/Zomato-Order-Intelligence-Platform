import pandas as pd
from pathlib import Path

# Step 1: Load datasets after outlier detection
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

# Step 2: Identify numeric columns
numeric_columns = train_df.select_dtypes(include=["number"]).columns.tolist()

# Do not impute the target or outlier flag as numeric features
exclude_columns = ["cancelled", "is_value_outlier", "delivery_time_min"]
numeric_columns = [col for col in numeric_columns if col not in exclude_columns]

# Step 3: Learn medians from training data only
train_medians = train_df[numeric_columns].median()

# Step 4: Learn weather mode from training data only
weather_mode = train_df["weather"].mode().iloc[0]

# Step 5: Apply training values to both datasets
train_df[numeric_columns] = train_df[numeric_columns].fillna(train_medians)

test_df[numeric_columns] = test_df[numeric_columns].fillna(train_medians)

train_df["weather"] = train_df["weather"].fillna(weather_mode)
test_df["weather"] = test_df["weather"].fillna(weather_mode)

# Step 6: Verify missing values
train_missing = int(train_df.isna().sum().sum())
test_missing = int(test_df.isna().sum().sum())

print("IMPUTATION RESULTS")
print("------------------")
print("Training missing cells:", train_missing)
print("Testing missing cells:", test_missing)
print("Weather mode:", weather_mode)

assert train_missing == 0, "Training data still has missing values"
assert test_missing == 0, "Testing data still has missing values"

# Step 7: Save imputed datasets
train_df.to_csv("data/train_imputed.csv", index=False)
test_df.to_csv("data/test_imputed.csv", index=False)

# Step 8: Append results to audit report
report_path = Path("reports/partA_data_audit.md")

with report_path.open("a", encoding="utf-8") as file:
    file.write("\n\n## Imputation\n\n")
    file.write("| Dataset | Rows | Missing Cells After Imputation |\n")
    file.write("|---|---:|---:|\n")
    file.write(f"| Training | {len(train_df)} | {train_missing} |\n")
    file.write(f"| Testing | {len(test_df)} | {test_missing} |\n")

print("\nImputation completed successfully!")
print("Imputed datasets saved successfully!")
