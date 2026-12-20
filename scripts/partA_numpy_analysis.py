
import pandas as pd
import numpy as np

# Step 1: Load imputed training data
df = pd.read_csv("data/train_imputed.csv")

# Step 2: Load Pandas analysis results
pandas_city = pd.read_csv("reports/city_slow_delivery.csv")
pandas_summary = pd.read_csv("reports/city_weather_summary.csv")

# Step 3: Prepare NumPy arrays
delivery = df["delivery_time_min"].to_numpy(dtype=float)
cities = df["city"].astype(str).str.strip().to_numpy()
weather = df["weather"].astype(str).str.strip().str.lower().to_numpy()

city_order = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
weather_order = ["clear", "rain", "heavy_rain"]
# -------------------------------------------------
# PART A: Percentage of slow deliveries by city
# -------------------------------------------------

numpy_slow_percentages = []

for city in city_order:
    city_mask = cities == city

    total_orders = np.sum(city_mask)
    slow_orders = np.sum(city_mask & (delivery > 60))

    percentage = (
        (slow_orders / total_orders) * 100
        if total_orders > 0 else np.nan
    )

    numpy_slow_percentages.append(percentage)

numpy_slow_percentages = np.array(numpy_slow_percentages)

# Match Pandas results to the same city order
pandas_slow_percentages = (
    pandas_city.set_index("city")
    .reindex(city_order)["slow_delivery_percentage"]
    .to_numpy(dtype=float)
)

slow_difference = np.abs(
    numpy_slow_percentages - pandas_slow_percentages
)

print("NumPy slow delivery percentages:")
for city, value in zip(city_order, numpy_slow_percentages):
    print(f"{city}: {value:.6f}%")

print("\nPandas slow delivery percentages:")
print(pandas_slow_percentages)

print("\nMaximum slow-delivery difference:")
print(np.nanmax(slow_difference))

assert np.allclose(
    numpy_slow_percentages,
    pandas_slow_percentages,
    atol=1e-6,
    equal_nan=True
), "Slow delivery percentages do not match!"

# -------------------------------------------------
# PART B: 5 x 3 Mean delivery time matrix
# -------------------------------------------------

numpy_mean_matrix = np.full((5, 3), np.nan)

for i, city in enumerate(city_order):
    for j, condition in enumerate(weather_order):

        mask = (cities == city) & (weather == condition)

        if np.any(mask):
            numpy_mean_matrix[i, j] = np.mean(delivery[mask])

# Create matching Pandas matrix
pandas_mean_matrix = (
    pandas_summary.pivot(
        index="city",
        columns="weather",
        values="mean_delivery_time"
    )
    .reindex(index=city_order, columns=weather_order)
    .to_numpy(dtype=float)
)

# Calculate absolute difference
matrix_difference = np.abs(
    numpy_mean_matrix - pandas_mean_matrix
)

print("\nNumPy Mean Matrix:")
print(numpy_mean_matrix)

print("\nPandas Mean Matrix:")
print(pandas_mean_matrix)

print("\nDifference Matrix:")
print(matrix_difference)

print("\nMaximum Matrix Difference:")
print(np.nanmax(matrix_difference))

# Final validation
# Check city-weather combinations with zero observations

print("\nCity and Weather Combination Counts:")

count_matrix = pd.crosstab(
    df["city"],
    df["weather"]
).reindex(
    index=city_order,
    columns=weather_order,
    fill_value=0
)

print(count_matrix)

print("\nMissing Combinations:")
missing_combinations = count_matrix.stack()
missing_combinations = missing_combinations[
    missing_combinations == 0
]

if missing_combinations.empty:
    print("None - all city-weather combinations are present.")
else:
    print(missing_combinations)
# Final validation
# Final validation

print("\nNumPy Mean Matrix:")
print(numpy_mean_matrix)

print("\nPandas Mean Matrix:")
print(pandas_mean_matrix)

print("\nMaximum Matrix Difference:")
print(np.nanmax(np.abs(
    numpy_mean_matrix - pandas_mean_matrix
)))

# Check that both matrices have NaN in the same positions
assert np.array_equal(
    np.isnan(numpy_mean_matrix),
    np.isnan(pandas_mean_matrix)
), "Missing combinations do not match!"

# Compare both matrices, allowing NaN in the same positions
assert np.allclose(
    numpy_mean_matrix,
    pandas_mean_matrix,
    atol=1e-6,
    equal_nan=True
), "NumPy and Pandas results do not match!"

print("\nPASS: NumPy and Pandas results match within 1e-6!")