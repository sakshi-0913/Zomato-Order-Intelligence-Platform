import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet

from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import build_features, make_eta_preprocessor

# ============================================================
# 1. PROJECT PATHS AND DATA LOADING
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")

target = "delivery_time_min"

print("\n========================================")
print(" ZOMATO ORDER INTELLIGENCE PLATFORM")
print(" ETA PREDICTION MODEL")
print("========================================")

print("Training rows:", len(train))
print("Testing rows:", len(test))

# Validate target
if target not in train.columns or target not in test.columns:
    raise ValueError("Target column is missing.")

if train[target].isna().any():
    raise ValueError("Training target contains missing values.")

if test[target].isna().any():
    raise ValueError("Testing target contains missing values.")


# ============================================================
# 2. TRAIN-VALIDATION SPLIT
# ============================================================

X = train.drop(columns=[target])
y = train[target]

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.20, random_state=42)

print("\n========================================")
print(" TRAIN-VALIDATION SPLIT")
print("========================================")

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))

# Test data remains untouched.


# ============================================================
# 3. BASELINE MODEL
# ============================================================

baseline_prediction = y_train.mean()

baseline_predictions = np.full(len(y_val), baseline_prediction)

baseline_rmse = np.sqrt(mean_squared_error(y_val, baseline_predictions))

baseline_mae = mean_absolute_error(y_val, baseline_predictions)

baseline_r2 = r2_score(y_val, baseline_predictions)

print("\n========================================")
print(" BASELINE MODEL")
print("========================================")

print("Training mean:", round(baseline_prediction, 3))
print("Validation RMSE:", round(baseline_rmse, 3))
print("Validation MAE:", round(baseline_mae, 3))
print("Validation R2:", round(baseline_r2, 4))


# ============================================================
# 4. RESTAURANT FREQUENCY
# ============================================================

# Calculate frequency only from training data.

freq_counts = X_train["restaurant_id"].value_counts()

print("\nRestaurant frequency calculated.")
print("Unique restaurants:", len(freq_counts))


# ============================================================
# 5. DEFINE MACHINE LEARNING MODELS
# ============================================================

models = {
    "Linear Regression": LinearRegression(),
    "KNN": KNeighborsRegressor(n_neighbors=5),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.1, max_iter=10000),
    "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000),
    "Random Forest": RandomForestRegressor(
        n_estimators=200, max_depth=15, min_samples_split=5, random_state=42, n_jobs=-1
    ),
}


# ============================================================
# 6. CREATE COMPLETE ML PIPELINES
# ============================================================

pipelines = {}

for name, model in models.items():

    is_linear = name != "Random Forest"

    pipeline = Pipeline(
        [
            (
                "feature_engineering",
                FunctionTransformer(
                    build_features, kw_args={"freq_counts": freq_counts}, validate=False
                ),
            ),
            ("preprocessing", make_eta_preprocessor(linear=is_linear)),
            ("model", model),
        ]
    )

    pipelines[name] = pipeline


# ============================================================
# 7. TRAIN AND EVALUATE MODELS
# ============================================================

results = []

trained_models = {}

for name, pipeline in pipelines.items():

    print("\n----------------------------------------")
    print("Training:", name)
    print("----------------------------------------")

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    rmse = np.sqrt(mean_squared_error(y_val, predictions))

    mae = mean_absolute_error(y_val, predictions)

    r2 = r2_score(y_val, predictions)

    results.append({"Model": name, "RMSE": rmse, "MAE": mae, "R2": r2})

    trained_models[name] = pipeline

    print("RMSE:", round(rmse, 3))
    print("MAE:", round(mae, 3))
    print("R2:", round(r2, 4))


# ============================================================
# 8. MODEL COMPARISON
# ============================================================

# Add baseline to comparison.

results.append(
    {
        "Model": "Mean Baseline",
        "RMSE": baseline_rmse,
        "MAE": baseline_mae,
        "R2": baseline_r2,
    }
)

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(by="RMSE", ascending=True).reset_index(drop=True)

print("\n========================================")
print(" ETA MODEL COMPARISON")
print("========================================")

print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


# ============================================================
# 9. SELECT BEST MODEL
# ============================================================

model_results = results_df[results_df["Model"] != "Mean Baseline"]

best_model_name = model_results.iloc[0]["Model"]

best_rmse = model_results.iloc[0]["RMSE"]

best_mae = model_results.iloc[0]["MAE"]

best_r2 = model_results.iloc[0]["R2"]

improvement = ((baseline_rmse - best_rmse) / baseline_rmse) * 100

best_model = trained_models[best_model_name]

print("\n========================================")
print(" BEST ETA MODEL")
print("========================================")

print("Best model:", best_model_name)
print("Best RMSE:", round(best_rmse, 3))
print("Best MAE:", round(best_mae, 3))
print("Best R2:", round(best_r2, 4))

print("RMSE improvement:", round(improvement, 2), "%")


# ============================================================
# 10. SAVE VALIDATION RESULTS
# ============================================================

report_dir = ROOT / "reports"

report_dir.mkdir(parents=True, exist_ok=True)

results_df.to_csv(report_dir / "eta_validation_results.csv", index=False)

print("\nValidation results CSV saved.")


# ============================================================
# 11. GENERATE ETA MODEL REPORT
# ============================================================

report = f"""
# Part B - ETA Prediction Model

## 1. Problem Framing

Business objective:
Provide customers with reliable delivery-time estimates.

- Target: delivery_time_min
- Problem: Supervised Machine Learning - Regression
- Evaluation metric: RMSE
- Secondary metrics: MAE and R2

## 2. Dataset Split

- Original training rows: {len(train)}
- Training split rows: {len(X_train)}
- Validation rows: {len(X_val)}
- Test rows: {len(test)}
- Random state: 42

## 3. Baseline Model

- Model: Training Mean Predictor
- Training mean: {baseline_prediction:.3f}
- Validation RMSE: {baseline_rmse:.3f}
- Validation MAE: {baseline_mae:.3f}
- Validation R2: {baseline_r2:.4f}

## 4. Feature Engineering

Implemented features:

- Restaurant information merging
- Hour extraction
- Peak hour identification
- Cyclical hour encoding
- Restaurant frequency
- Distance-rain interaction
- Distance bands

Restaurant frequency was calculated using
training data only.

## 5. Models Evaluated

1. Linear Regression
2. KNN
3. Ridge Regression
4. Lasso Regression
5. ElasticNet
6. Random Forest

## 6. Best Validation Model

- Model: {best_model_name}
- RMSE: {best_rmse:.3f}
- MAE: {best_mae:.3f}
- R2: {best_r2:.4f}

## 7. Baseline Improvement

RMSE improvement over baseline:
{improvement:.2f} percent.

Required improvement: 30 percent.

30 percent criterion achieved:
{"YES" if improvement >= 30 else "NO"}

## 8. Data Leakage Prevention

- Test data was not used for model selection.
- Restaurant frequency was calculated from training data.
- Validation data was used for model comparison.
- Test data is reserved for final evaluation.

## 9. Next Steps

- Cross-validation
- Hyperparameter tuning
- XGBoost evaluation
- Residual analysis
- Final test evaluation
- Model serialization
"""

report_path = report_dir / "partB_eta_model.md"

report_path.write_text(report, encoding="utf-8")

print("\nModel report saved:", report_path)


# ============================================================
# 12. FINAL STATUS
# ============================================================

print("\n========================================")
print(" ETA BASE MODEL EXPERIMENT COMPLETED")
print("========================================")

print("Models trained:", len(models))
print("Best model:", best_model_name)
print("Baseline improvement:", round(improvement, 2), "%")

print("\nGenerated files:")
print("- reports/eta_validation_results.csv")
print("- reports/partB_eta_model.md")

print("\nTest dataset has not been used for model selection.")
print("Next: Cross-validation and hyperparameter tuning.")
