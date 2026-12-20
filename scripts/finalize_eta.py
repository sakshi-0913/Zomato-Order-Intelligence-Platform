
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import ElasticNet
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from src.features import (
    build_features,
    make_eta_preprocessor
)

# Project paths
ROOT = Path(__file__).resolve().parents[1]

# Load datasets
train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")

target = "delivery_time_min"

# Separate features and target
X_train = train.drop(columns=[target])
y_train = train[target]

X_test = test.drop(columns=[target])
y_test = test[target]

# Restaurant frequency from complete training data
freq_counts = X_train["restaurant_id"].value_counts()

# Best model from hyperparameter tuning
best_model = Pipeline([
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
    (
        "model",
        ElasticNet(
            alpha=0.001,
            l1_ratio=0.8,
            max_iter=10000
        )
    )
])

# Train final model
print("Training final ETA model...")

best_model.fit(X_train, y_train)

# Test predictions
predictions = best_model.predict(X_test)

# Evaluation metrics
rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

mae = mean_absolute_error(y_test, predictions)

r2 = r2_score(y_test, predictions)

# Display results
print("\nFINAL ETA MODEL RESULTS")
print("=======================")

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Model: ElasticNet")
print("Alpha: 0.001")
print("L1 ratio: 0.8")

print("Test RMSE:", round(rmse, 4))
print("Test MAE:", round(mae, 4))
print("Test R2:", round(r2, 4))

# Save trained model
model_dir = ROOT / "models"
model_dir.mkdir(exist_ok=True)

joblib.dump(
    best_model,
    model_dir / "eta_pipeline.joblib"
)

# Save final report
report = f"""# Final ETA Prediction Model

## Selected Model

- Model: ElasticNet
- Alpha: 0.001
- L1 ratio: 0.8
- Selection: Five-fold cross-validation

## Final Test Evaluation

- Test RMSE: {rmse:.4f} minutes
- Test MAE: {mae:.4f} minutes
- Test R2: {r2:.4f}

## Model Artifact

Saved at: models/eta_pipeline.joblib

## Conclusion

The final ETA model was trained on the complete
training dataset using the selected hyperparameters.
Test metrics are reported as final evaluation results.
"""

report_dir = ROOT / "reports"
report_dir.mkdir(exist_ok=True)

(report_dir / "partB_eta_final_report.md").write_text(
    report,
    encoding="utf-8"
)

print("\nModel saved: models/eta_pipeline.joblib")
print("Report saved: reports/partB_eta_final_report.md")

print("\nFINAL ETA MODEL TRAINING COMPLETED!")
