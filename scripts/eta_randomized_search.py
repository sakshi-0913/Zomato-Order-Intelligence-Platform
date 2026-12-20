
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    KFold,
    RandomizedSearchCV,
    ParameterSampler
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from src.features import build_features, make_eta_preprocessor


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
EXPERIMENTS_DIR = ROOT / "experiments"

REPORTS_DIR.mkdir(exist_ok=True)
EXPERIMENTS_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 1. Load training data and create fixed split
# --------------------------------------------------

df = pd.read_csv(DATA_DIR / "train.csv")

X = df.drop(columns=["delivery_time_min"])
y = df["delivery_time_min"]

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Counts are calculated from the training portion only.
freq_counts = X_train["restaurant_id"].value_counts().to_dict()

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))


# --------------------------------------------------
# 2. Build leakage-safe preprocessing pipeline
# --------------------------------------------------

preprocessor = make_eta_preprocessor()

feature_builder = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False
)

pipeline = Pipeline([
    ("features", feature_builder),
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        random_state=42,
        n_jobs=1
    ))
])


# --------------------------------------------------
# 3. Define randomized search space
# --------------------------------------------------

param_distributions = {
    "model__n_estimators": [100, 150, 200, 250, 300],
    "model__max_depth": [8, 10, 12, 15, 18, 20, None],
    "model__min_samples_split": [2, 5, 8, 10, 12],
    "model__min_samples_leaf": [1, 2, 3, 4],
    "model__max_features": ["sqrt", 0.7, 1.0]
}

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=20,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    random_state=42,
    n_jobs=1,
    verbose=1,
    return_train_score=False
)


# --------------------------------------------------
# 4. Run randomized search
# --------------------------------------------------

print("\nStarting 20-configuration randomized search...")

random_search.fit(X_train, y_train)

print("\nBest parameters:")
print(random_search.best_params_)

print("\nBest CV RMSE:")
print(round(-random_search.best_score_, 4))


# --------------------------------------------------
# 5. Evaluate each sampled configuration on validation
# --------------------------------------------------

sampled_parameters = list(
    ParameterSampler(
        param_distributions,
        n_iter=20,
        random_state=42
    )
)

cv_results = random_search.cv_results_

experiment_rows = []

for i, params in enumerate(sampled_parameters):
    candidate = pipeline.set_params(**params)
    candidate.fit(X_train, y_train)

    val_predictions = candidate.predict(X_val)

    val_rmse = np.sqrt(
        mean_squared_error(y_val, val_predictions)
    )

    experiment_rows.append({
        "run_id": f"RANDOM_{i + 1:03d}",
        "model": "Random Forest",
        "params_json": json.dumps(params, sort_keys=True),
        "cv_rmse_mean": -cv_results["mean_test_score"][i],
        "cv_rmse_std": cv_results["std_test_score"][i],
        "val_rmse": val_rmse
    })

    print(
        f"Configuration {i + 1}/20 | "
        f"CV RMSE: {experiment_rows[-1]['cv_rmse_mean']:.4f} | "
        f"Validation RMSE: {val_rmse:.4f}"
    )


# --------------------------------------------------
# 6. Save randomized search results
# --------------------------------------------------

results_df = pd.DataFrame(experiment_rows)

results_df.to_csv(
    REPORTS_DIR / "eta_randomized_search_results.csv",
    index=False
)


# --------------------------------------------------
# 7. Append runs to experiment log
# --------------------------------------------------

log_path = EXPERIMENTS_DIR / "experiment_log.csv"

log = pd.read_csv(log_path)

# Do not duplicate randomized runs if script is run again.
log = log[
    ~log["run_id"].astype(str).str.startswith("RANDOM_")
].copy()

data_hash = __import__("hashlib").sha256(
    (DATA_DIR / "train.csv").read_bytes()
).hexdigest().upper()

new_log_rows = []

for row in experiment_rows:
    new_log_rows.append({
        "run_id": row["run_id"],
        "model": row["model"],
        "data_version": data_hash,
        "params_json": row["params_json"],
        "cv_rmse_mean": row["cv_rmse_mean"],
        "cv_rmse_std": row["cv_rmse_std"],
        "val_rmse": row["val_rmse"],
        "test_rmse": np.nan,
        "test_mae": np.nan,
        "test_r2": np.nan,
        "notes": (
            "RandomizedSearchCV; 20 sampled configurations; "
            "five-fold CV; fixed 80/20 validation split."
        )
    })

new_log = pd.DataFrame(new_log_rows)

log = pd.concat(
    [log, new_log],
    ignore_index=True
)

log.to_csv(log_path, index=False)


# --------------------------------------------------
# 8. Summary
# --------------------------------------------------

print("\nRANDOMIZED SEARCH COMPLETED")
print("Configurations evaluated:", len(results_df))
print("Best CV RMSE:", round(-random_search.best_score_, 4))
print("Best parameters:", random_search.best_params_)
print("Experiment log total rows:", len(log))
print("Saved:", REPORTS_DIR / "eta_randomized_search_results.csv")
print("Updated:", log_path)
print("The existing FINAL row and its test metrics were preserved.")
