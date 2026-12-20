
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import build_features, make_eta_preprocessor


ROOT = Path(__file__).resolve().parents[1]

train = pd.read_csv(ROOT / "data" / "train.csv")

target = "delivery_time_min"

X = train.drop(columns=[target])
y = train[target]

# Reuse the official ETA validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Restaurant frequency from training split only
freq_counts = X_train["restaurant_id"].value_counts()

# Complete pipeline
pipeline = Pipeline([
    (
        "feature_engineering",
        FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
            validate=False
        )
    ),
    (
        "preprocessing",
        make_eta_preprocessor(linear=True)
    ),
    ("model", LinearRegression())
])

# Fit on ETA training split only
pipeline.fit(X_train, y_train)

# Extract fitted preprocessing and model
preprocessor = pipeline.named_steps["preprocessing"]
model = pipeline.named_steps["model"]

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# Coefficients
coefficients = model.coef_

coef_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient_minutes": coefficients,
    "absolute_coefficient": np.abs(coefficients)
})

coef_df = coef_df.sort_values(
    "absolute_coefficient",
    ascending=False
)

top3 = coef_df.head(3).copy()

# Explain dummy coefficients relative to baseline category
categorical_transformer = preprocessor.named_transformers_["categorical"]
encoder = categorical_transformer.named_steps["encoder"]

categorical_features = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band"
]

baseline_categories = dict(zip(
    categorical_features,
    encoder.categories_
))

def get_interpretation(feature, coefficient):
    if feature.startswith("categorical__"):
        encoded_name = feature.replace("categorical__", "")
        for column, categories in baseline_categories.items():
            prefix = column + "_"
            if encoded_name.startswith(prefix):
                baseline = categories[0]
                direction = "higher" if coefficient > 0 else "lower"
                return (
                    f"Compared with baseline category '{baseline}', "
                    f"this category is associated with a {abs(coefficient):.4f} "
                    f"minute {direction} prediction, holding other features constant."
                )

    direction = "increases" if coefficient > 0 else "decreases"
    return (
        f"A one-unit increase in this transformed feature {direction} "
        f"the predicted ETA by {abs(coefficient):.4f} minutes, "
        f"holding other features constant."
    )

top3["interpretation"] = [
    get_interpretation(row["feature"], row["coefficient_minutes"])
    for _, row in top3.iterrows()
]

print("\nTOP 3 LINEAR REGRESSION COEFFICIENTS")
print("===================================")

for _, row in top3.iterrows():
    print("\nFeature:", row["feature"])
    print("Coefficient:", round(row["coefficient_minutes"], 5))
    print("Interpretation:", row["interpretation"])

output = ROOT / "reports" / "eta_linear_top3_coefficients.csv"
top3.to_csv(output, index=False)

print("\nSaved:", output)
