import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import clean_orders

# Step 1: Load raw dataset
raw_df = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

# Step 2: Clean dataset
cleaned_df = clean_orders(raw_df)

# Step 3: Split into training and testing data
train_df, test_df = train_test_split(
    cleaned_df, test_size=0.20, random_state=42, stratify=cleaned_df["cancelled"]
)

# Step 4: Verify split
print("\n========== TRAIN TEST SPLIT ==========\n")

print("Original cleaned rows:", len(cleaned_df))
print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))

print("\nTraining percentage:", round(len(train_df) / len(cleaned_df) * 100, 2), "%")

print("Testing percentage:", round(len(test_df) / len(cleaned_df) * 100, 2), "%")

print("\nCancellation distribution:")

print("Original:")
print(cleaned_df["cancelled"].value_counts(normalize=True))

print("\nTraining:")
print(train_df["cancelled"].value_counts(normalize=True))

print("\nTesting:")
print(test_df["cancelled"].value_counts(normalize=True))

# Step 5: Save files
train_df.to_csv("data/train.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

# Step 6: Final checks
assert len(train_df) + len(test_df) == len(cleaned_df)
assert len(train_df) == 9568
assert len(test_df) == 2392

print("\nTraining and testing files saved successfully!")
