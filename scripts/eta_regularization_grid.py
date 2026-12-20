
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error

from src.features import build_features, make_eta_preprocessor


ROOT = Path(__file__).resolve().parents[1]

train = pd.read_csv(ROOT / "data" / "train.csv")

target = "delivery_time_min"
X = train.drop(columns=[target])
y = train[target]

kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Eight logarithmically spaced regularisation strengths
alphas = np.logspace(-4, 1, 8)

results = []

print("ETA REGULARISATION GRID SEARCH")
print("==============================")
print("Alpha values:", alphas)

# Define configurations
configs = []

for alpha in alphas:
    configs.append(("Ridge", {"alpha": float(alpha)}))
    configs.append(("Lasso", {"alpha": float(alpha)}))

    for ratio in [0.2, 0.5, 0.8]:
        configs.append((
            "ElasticNet",
            {
                "alpha": float(alpha),
                "l1_ratio": ratio
            }
        ))

# Five-fold cross-validation
for model_name, params in configs:

    fold_rmse = []

    for train_idx, val_idx in kf.split(X):

        X_train = X.iloc[train_idx].copy()
        X_val = X.iloc[val_idx].copy()

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        # Training-fold-only restaurant frequency
        freq_counts = X_train["restaurant_id"].value_counts()

        X_train_fe = build_features(X_train, freq_counts)
        X_val_fe = build_features(X_val, freq_counts)

        # Fit preprocessing on training fold only
        preprocessor = make_eta_preprocessor(linear=True)

        X_train_processed = preprocessor.fit_transform(X_train_fe)
        X_val_processed = preprocessor.transform(X_val_fe)

        # Create current model
        if model_name == "Ridge":
            model = Ridge(**params)
        elif model_name == "Lasso":
            model = Lasso(**params, max_iter=50000)
        else:
            model = ElasticNet(**params, max_iter=50000)

        model.fit(X_train_processed, y_train)

        predictions = model.predict(X_val_processed)

        rmse = np.sqrt(mean_squared_error(y_val, predictions))
        fold_rmse.append(rmse)

    results.append({
        "model": model_name,
        "params_json": str(params),
        "alpha": params["alpha"],
        "l1_ratio": params.get("l1_ratio", np.nan),
        "mean_cv_rmse": np.mean(fold_rmse),
        "std_cv_rmse": np.std(fold_rmse)
    })

    print(
        f"{model_name:10s} | {params} | "
        f"Mean RMSE: {np.mean(fold_rmse):.5f}"
    )

results_df = pd.DataFrame(results)

results_df = results_df.sort_values("mean_cv_rmse")

# Save all results
output = ROOT / "reports" / "eta_regularization_grid_results.csv"
results_df.to_csv(output, index=False)

print("\nBEST CONFIGURATION BY MODEL")
print("===========================")

for model_name in ["Ridge", "Lasso", "ElasticNet"]:
    best = (
        results_df[results_df["model"] == model_name]
        .sort_values("mean_cv_rmse")
        .iloc[0]
    )

    print(
        f"{model_name}: alpha={best['alpha']:.6g}, "
        f"l1_ratio={best['l1_ratio']}, "
        f"CV RMSE={best['mean_cv_rmse']:.5f}"
    )

# Fit best Lasso on the complete training data
# This is for coefficient inspection, not test evaluation.
best_lasso = (
    results_df[results_df["model"] == "Lasso"]
    .sort_values("mean_cv_rmse")
    .iloc[0]
)

freq_counts = X["restaurant_id"].value_counts()
X_features = build_features(X, freq_counts)

preprocessor = make_eta_preprocessor(linear=True)
X_processed = preprocessor.fit_transform(X_features)

lasso = Lasso(
    alpha=float(best_lasso["alpha"]),
    max_iter=50000
)

lasso.fit(X_processed, y)

feature_names = preprocessor.get_feature_names_out()
coefficients = lasso.coef_

zero_mask = coefficients == 0

zero_features = [
    feature_names[i]
    for i in np.where(zero_mask)[0]
]

nonzero_features = [
    feature_names[i]
    for i in np.where(~zero_mask)[0]
]

print("\nBEST LASSO COEFFICIENT ANALYSIS")
print("==============================")
print("Selected alpha:", best_lasso["alpha"])
print("Exactly zero coefficients:", len(zero_features))
print("Non-zero coefficients:", len(nonzero_features))

print("\nFeatures set exactly to zero:")
for feature in zero_features:
    print("-", feature)

zero_report = pd.DataFrame({
    "zeroed_feature": zero_features
})

zero_report.to_csv(
    ROOT / "reports" / "eta_lasso_zero_coefficients.csv",
    index=False
)

print("\nSaved:")
print("reports/eta_regularization_grid_results.csv")
print("reports/eta_lasso_zero_coefficients.csv")

print(
    "\nLasso can set coefficients exactly to zero because "
    "its L1 penalty encourages sparse solutions. "
    "Ridge uses an L2 penalty, which shrinks coefficients "
    "but generally does not make them exactly zero."
)
