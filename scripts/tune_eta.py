
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge, LinearRegression, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from src.features import build_features, make_eta_preprocessor


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

train = pd.read_csv(ROOT / "data" / "train.csv")

target = "delivery_time_min"

X = train.drop(columns=[target])
y = train[target]

print("ETA CROSS VALIDATION")
print("====================")
print("Training rows:", len(X))


# ============================================================
# 2. DEFINE 5-FOLD CROSS VALIDATION
# ============================================================

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ============================================================
# 3. DEFINE MODELS
# ============================================================

models = {
    "Ridge": Ridge(alpha=1.0),

    "Linear Regression": LinearRegression(),

    "ElasticNet": ElasticNet(
        alpha=0.1,
        l1_ratio=0.5,
        max_iter=10000
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
}


# ============================================================
# 4. CROSS VALIDATION LOOP
# ============================================================

results = []

for model_name, model in models.items():

    print(f"\nEvaluating {model_name}...")

    fold_rmse = []
    fold_mae = []
    fold_r2 = []

    for fold, (train_idx, val_idx) in enumerate(
        kf.split(X), start=1
    ):

        X_train = X.iloc[train_idx].copy()
        X_val = X.iloc[val_idx].copy()

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        # Calculate restaurant frequency
        # Only using the current training fold

        freq_counts = X_train["restaurant_id"].value_counts()

        # Feature engineering

        X_train_features = build_features(
            X_train, freq_counts
        )

        X_val_features = build_features(
            X_val, freq_counts
        )

        # Fresh preprocessing for each fold

        preprocessor = make_eta_preprocessor(
            linear=model_name != "Random Forest"
        )

        X_train_transformed = preprocessor.fit_transform(
            X_train_features
        )

        X_val_transformed = preprocessor.transform(
            X_val_features
        )

        # Train model

        model_fold = model.__class__(
            **model.get_params()
        )

        model_fold.fit(
            X_train_transformed,
            y_train
        )

        # Predict validation fold

        predictions = model_fold.predict(
            X_val_transformed
        )

        # Evaluation metrics

        rmse = np.sqrt(
            mean_squared_error(y_val, predictions)
        )

        mae = mean_absolute_error(
            y_val, predictions
        )

        r2 = r2_score(
            y_val, predictions
        )

        fold_rmse.append(rmse)
        fold_mae.append(mae)
        fold_r2.append(r2)

        print(
            f"Fold {fold}: "
            f"RMSE={rmse:.3f}, "
            f"MAE={mae:.3f}, "
            f"R2={r2:.4f}"
        )

    # Store average results

    results.append({
        "Model": model_name,
        "Mean_RMSE": np.mean(fold_rmse),
        "Std_RMSE": np.std(fold_rmse),
        "Mean_MAE": np.mean(fold_mae),
        "Mean_R2": np.mean(fold_r2)
    })


# ============================================================
# 5. COMPARE CROSS VALIDATION RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Mean_RMSE"
)

print("\nCROSS VALIDATION COMPARISON")
print("===========================")

print(
    results_df.to_string(index=False)
)


# ============================================================
# 6. IDENTIFY BEST MODEL
# ============================================================

best_model = results_df.iloc[0]

print("\nBEST CROSS VALIDATED MODEL")
print("==========================")

print("Model:", best_model["Model"])

print(
    "Mean RMSE:",
    round(best_model["Mean_RMSE"], 4)
)

print(
    "Mean MAE:",
    round(best_model["Mean_MAE"], 4)
)

print(
    "Mean R2:",
    round(best_model["Mean_R2"], 4)
)


# ============================================================
# 7. SAVE RESULTS
# ============================================================

report_dir = ROOT / "reports"

report_dir.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    report_dir / "eta_cross_validation_results.csv",
    index=False
)

print("\nResults saved successfully!")

print(
    "File:",
    report_dir / "eta_cross_validation_results.csv"
)

print("\nETA CROSS VALIDATION COMPLETED!")

# ============================================================
# TASK 2: ETA HYPERPARAMETER TUNING
# ============================================================

from sklearn.model_selection import ParameterGrid
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import pandas as pd
import numpy as np

print("\nETA HYPERPARAMETER TUNING")
print("=========================")

# Load training data
train = pd.read_csv(ROOT / "data" / "train.csv")

X = train.drop(columns=[target])
y = train[target]

# Use the same 5-fold strategy
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Parameter grids
parameter_grids = {
    "Ridge": {
        "model": Ridge(),
        "params": {
            "alpha": [0.01, 0.1, 1.0, 10.0, 100.0]
        }
    },

    "ElasticNet": {
        "model": ElasticNet(max_iter=10000),
        "params": {
            "alpha": [0.001, 0.01, 0.1],
            "l1_ratio": [0.2, 0.5, 0.8]
        }
    },

    "Random Forest": {
        "model": RandomForestRegressor(
            random_state=42,
            n_jobs=-1
        ),
        "params": {
            "n_estimators": [100],
            "max_depth": [10, 15],
            "min_samples_split": [2, 5]
        }
    }
}

tuning_results = []

# Search all parameter combinations
for model_name, config in parameter_grids.items():

    print(f"\nTuning {model_name}...")

    for params in ParameterGrid(config["params"]):

        fold_scores = []

        for train_idx, val_idx in kf.split(X):

            X_train = X.iloc[train_idx].copy()
            X_val = X.iloc[val_idx].copy()

            y_train = y.iloc[train_idx]
            y_val = y.iloc[val_idx]

            # Fold-specific restaurant frequency
            freq_counts = X_train[
                "restaurant_id"
            ].value_counts()

            # Feature engineering
            X_train_fe = build_features(
                X_train, freq_counts
            )

            X_val_fe = build_features(
                X_val, freq_counts
            )

            # Preprocessing
            preprocessor = make_eta_preprocessor(
                linear=model_name != "Random Forest"
            )

            X_train_processed = preprocessor.fit_transform(
                X_train_fe
            )

            X_val_processed = preprocessor.transform(
                X_val_fe
            )

            # Create model with current parameters
            model = config["model"].__class__(
                **{
                    **config["model"].get_params(),
                    **params
                }
            )

            model.fit(X_train_processed, y_train)

            predictions = model.predict(X_val_processed)

            rmse = np.sqrt(
                mean_squared_error(y_val, predictions)
            )

            fold_scores.append(rmse)

        mean_rmse = np.mean(fold_scores)

        tuning_results.append({
            "Model": model_name,
            "Parameters": str(params),
            "Mean_RMSE": mean_rmse,
            "Std_RMSE": np.std(fold_scores)
        })

        print(
            f"Parameters: {params} | "
            f"Mean RMSE: {mean_rmse:.4f}"
        )


# Compare all tuning experiments
tuning_df = pd.DataFrame(tuning_results)

tuning_df = tuning_df.sort_values("Mean_RMSE")

print("\nHYPERPARAMETER TUNING RESULTS")
print("============================")

print(tuning_df.to_string(index=False))

# Best configuration
best_result = tuning_df.iloc[0]

print("\nBEST TUNED MODEL")
print("================")

print("Model:", best_result["Model"])
print("Parameters:", best_result["Parameters"])
print("Mean RMSE:", round(best_result["Mean_RMSE"], 4))

# Save results
tuning_df.to_csv(
    ROOT / "reports" / "eta_hyperparameter_results.csv",
    index=False
)

print("\nTuning results saved successfully!")
print("reports/eta_hyperparameter_results.csv")
