import pandas as pd
from pathlib import Path

# Step 1: Load datasets
train = pd.read_csv("data/train_imputed.csv")
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")

# Step 2: Remove customers.city to avoid duplicate city columns
if "city" in customers.columns:
    customers = customers.drop(columns=["city"])

# Step 3: Merge training data with restaurants
merged = train.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    indicator="_merge_restaurant",
    validate="many_to_one",
)

# Step 4: Merge with customers
merged = merged.merge(
    customers,
    on="customer_id",
    how="left",
    indicator="_merge_customer",
    validate="many_to_one",
)

# Step 5: Validate both merges
print("Restaurant merge results:")
print(merged["_merge_restaurant"].value_counts())

print("\nCustomer merge results:")
print(merged["_merge_customer"].value_counts())

assert (merged["_merge_restaurant"] == "both").all()
assert (merged["_merge_customer"] == "both").all()

print("\nPASS: No unmatched restaurant or customer records.")

# Step 6: Group analysis by city and weather
summary = (
    merged.groupby(["city", "weather"], observed=True)
    .agg(
        mean_delivery_time=("delivery_time_min", "mean"),
        order_count=("order_id", "count"),
        cancellation_rate=("cancelled", "mean"),
    )
    .reset_index()
)

summary["cancellation_rate"] *= 100

print("\nCity and Weather Analysis:")
print(summary.to_string(index=False))

# Step 7: Percentage of deliveries taking more than 60 minutes
city_slow_delivery = (
    merged.assign(slow_delivery=merged["delivery_time_min"] > 60)
    .groupby("city", observed=True)
    .agg(total_orders=("order_id", "count"), slow_orders=("slow_delivery", "sum"))
    .reset_index()
)

city_slow_delivery["slow_delivery_percentage"] = (
    city_slow_delivery["slow_orders"] / city_slow_delivery["total_orders"] * 100
)

print("\nSlow Delivery Percentage by City:")
print(city_slow_delivery.to_string(index=False))

# Step 8: Save reports
Path("reports").mkdir(exist_ok=True)

summary.to_csv("reports/city_weather_summary.csv", index=False)
city_slow_delivery.to_csv("reports/city_slow_delivery.csv", index=False)

print("\nMerge analysis completed successfully!")
