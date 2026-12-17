
import pandas as pd

from src.cleaning import clean_orders


# Load raw dataset
raw_df = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""]
)

# Apply cleaning
cleaned_df = clean_orders(raw_df)

print("\n========== DATA VALIDATION ==========\n")


# 1. Duplicate check
assert cleaned_df.duplicated().sum() == 0
print("PASS: No duplicate rows")


# 2. City validation
expected_cities = {
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune"
}

actual_cities = set(cleaned_df["city"].dropna().unique())

assert actual_cities == expected_cities
print("PASS: Exactly five valid city values")


# 3. Items validation
assert (cleaned_df["items"] >= 1).all()
print("PASS: All item counts are at least 1")


# 4. Distance validation
valid_distances = cleaned_df["distance_km"].dropna()

assert (valid_distances > 0).all()
print("PASS: All available distances are positive")


# 5. Timestamp validation
assert cleaned_df["order_ts"].notna().all()

start_date = pd.Timestamp("2026-01-01 00:00")
end_date = pd.Timestamp("2026-04-30 23:59")

assert cleaned_df["order_ts"].between(
    start_date,
    end_date
).all()

print("PASS: All timestamps are valid and within date range")


# 6. Order value validation
assert pd.api.types.is_numeric_dtype(
    cleaned_df["order_value_inr"]
)

print("PASS: order_value_inr is numeric")


# Final row count
assert len(cleaned_df) == 11960

print("\nFinal cleaned rows:", len(cleaned_df))
print("\nALL VALIDATION CHECKS PASSED!")
