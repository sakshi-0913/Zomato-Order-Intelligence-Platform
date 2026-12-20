
from pathlib import Path
import inspect

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import FunctionTransformer

from xgboost import XGBRegressor

from src.features import build_features, make_eta_preprocessor


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

REPORTS_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 1. Load data and create the same validation split
# --------------------------------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")

X = train_df.drop(columns=["delivery_time_min"])
y = train_df["delivery_time_min"]

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Restaurant frequencies are calculated from training data only.
freq_counts = X_train["restaurant_id"].value_counts().to_dict()

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))


# --------------------------------------------------
# 2. Feature engineering and preprocessing
# --------------------------------------------------

train_features = build_features(X_train.copy(), freq_counts)
val_features = build_features(X_val.copy(), freq_counts)

# Use the function's supported arguments.
preprocessor_parameters = inspect.signature(
    make_eta_preprocessor
).parameters

if "linear" in preprocessor_parameters:
    preprocessor = make_eta_preprocessor(linear=False)
else:
    preprocessor = make_eta_preprocessor()

X_train_processed = preprocessor.fit_transform(train_features)
X_val_processed = preprocessor.transform(val_features)

feature_names = preprocessor.get_feature_names_out()

print("Processed training shape:", X_train_processed.shape)
print("Processed validation shape:", X_val_processed.shape)


# --------------------------------------------------
# 3. Random Forest with Out-of-Bag evaluation
# --------------------------------------------------

rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    bootstrap=True,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_processed, y_train)

rf_val_predictions = rf_model.predict(X_val_processed)

rf_oob_r2 = rf_model.oob_score_
rf_val_r2 = r2_score(y_val, rf_val_predictions)

rf_val_rmse = np.sqrt(
    mean_squared_error(y_val, rf_val_predictions)
)

print("\nRANDOM FOREST RESULTS")
print("OOB R2:", round(rf_oob_r2, 4))
print("Validation R2:", round(rf_val_r2, 4))
print("Validation RMSE:", round(rf_val_rmse, 4))


# --------------------------------------------------
# 4. Random Forest impurity feature importance
# --------------------------------------------------

impurity_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": rf_model.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

top5_impurity = impurity_importance.head(5).copy()

print("\nTOP 5 IMPURITY IMPORTANCE")
print(top5_impurity.to_string(index=False))


# --------------------------------------------------
# 5. Random Forest permutation importance
# --------------------------------------------------

permutation = permutation_importance(
    rf_model,
    X_val_processed,
    y_val,
    n_repeats=3,
    random_state=42,
    scoring="neg_root_mean_squared_error",
    n_jobs=1
)

permutation_importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance_mean": permutation.importances_mean,
    "importance_std": permutation.importances_std
}).sort_values(
    "importance_mean",
    ascending=False
)

top5_permutation = permutation_importance_df.head(5).copy()

print("\nTOP 5 PERMUTATION IMPORTANCE")
print(top5_permutation.to_string(index=False))


# --------------------------------------------------
# 6. XGBoost with early stopping
# --------------------------------------------------

xgb_model = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=50,
    random_state=42,
    n_jobs=1
)

xgb_model.fit(
    X_train_processed,
    y_train,
    eval_set=[(X_val_processed, y_val)],
    verbose=False
)

xgb_val_predictions = xgb_model.predict(X_val_processed)

xgb_val_rmse = np.sqrt(
    mean_squared_error(y_val, xgb_val_predictions)
)

xgb_val_r2 = r2_score(y_val, xgb_val_predictions)

best_iteration = xgb_model.best_iteration

print("\nXGBOOST RESULTS")
print("Best iteration:", best_iteration)
print("Validation RMSE:", round(xgb_val_rmse, 4))
print("Validation R2:", round(xgb_val_r2, 4))


# --------------------------------------------------
# 7. Save result tables
# --------------------------------------------------

results = pd.DataFrame([
    {
        "model": "RandomForest",
        "oob_r2": rf_oob_r2,
        "validation_r2": rf_val_r2,
        "validation_rmse": rf_val_rmse,
        "best_iteration": np.nan
    },
    {
        "model": "XGBoost",
        "oob_r2": np.nan,
        "validation_r2": xgb_val_r2,
        "validation_rmse": xgb_val_rmse,
        "best_iteration": best_iteration
    }
])

results.to_csv(
    REPORTS_DIR / "eta_tree_ensemble_results.csv",
    index=False
)

top5_impurity.to_csv(
    REPORTS_DIR / "eta_rf_impurity_importance.csv",
    index=False
)

top5_permutation.to_csv(
    REPORTS_DIR / "eta_rf_permutation_importance.csv",
    index=False
)


# --------------------------------------------------
# 8. Save Markdown report
# --------------------------------------------------

report = f"""# Part B - Tree Ensemble Evaluation

## Validation protocol

The original training dataset was divided into 80% training
and 20% validation using random_state=42.

Restaurant frequency counts were calculated using only
the training portion. The preprocessing pipeline was fitted
on the training portion and applied to validation data.

The held-out test dataset was not used in this experiment.

## Random Forest

- OOB R2: {rf_oob_r2:.4f}
- Validation R2: {rf_val_r2:.4f}
- Validation RMSE: {rf_val_rmse:.4f} minutes

### Top 5 impurity-based feature importances

{top5_impurity.to_markdown(index=False)}

### Top 5 permutation feature importances

{top5_permutation.to_markdown(index=False)}

## XGBoost

- Best iteration: {best_iteration}
- Validation RMSE: {xgb_val_rmse:.4f} minutes
- Validation R2: {xgb_val_r2:.4f}

Early stopping was applied using the same validation split.
The validation data was not used for preprocessing fitting.

## Interpretation

OOB R2 estimates Random Forest performance using
out-of-bag training observations. Validation R2 measures
performance on the separate validation split.

Impurity importance measures how much features reduce
impurity within the fitted trees. Permutation importance
measures the reduction in validation performance when
a feature is shuffled.

The two methods can disagree because they measure
different aspects of feature importance. Correlated features
can also share or mask predictive information.

## Output files

- eta_tree_ensemble_results.csv
- eta_rf_impurity_importance.csv
- eta_rf_permutation_importance.csv
"""

with open(
    REPORTS_DIR / "partB_eta_tree_ensembles.md",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

print("\nSaved all Task 5 result files.")
