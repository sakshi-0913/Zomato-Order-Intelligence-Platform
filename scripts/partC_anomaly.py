import pandas as pd

# Load datasets
train = pd.read_csv("data/train_imputed.csv")
test = pd.read_csv("data/test_imputed.csv")
truth = pd.read_csv("data/anomaly_truth.csv")

# Combine training and testing data
orders = pd.concat([train, test], ignore_index=True)

print("Orders shape:", orders.shape)
print("\nOrders columns:")
print(orders.columns.tolist())

print("\nAnomaly truth shape:", truth.shape)
print("\nAnomaly truth columns:")
print(truth.columns.tolist())

print("\nMissing values:")
print(orders.isnull().sum())

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

# Actual anomaly labels using order_id
orders["actual_anomaly"] = (orders["order_id"].isin(truth["order_id"])).astype(int)

y_true = orders["actual_anomaly"].values

# Numeric feature for anomaly detection
value = orders["order_value_inr"]

# ==================================================
# METHOD 1: Z-SCORE
# ==================================================

mean_value = value.mean()
std_value = value.std(ddof=0)

z_scores = (value - mean_value) / std_value

orders["zscore_anomaly"] = (z_scores.abs() > 3).astype(int)

# ==================================================
# METHOD 2: IQR
# ==================================================

Q1 = value.quantile(0.25)
Q3 = value.quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

orders["iqr_anomaly"] = ((value < lower_limit) | (value > upper_limit)).astype(int)

# ==================================================
# METHOD 3: ISOLATION FOREST
# ==================================================

features = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]

imputer = SimpleImputer(strategy="median")

X_anomaly = imputer.fit_transform(orders[features])

isolation_forest = IsolationForest(contamination=0.01, random_state=42)

predictions = isolation_forest.fit_predict(X_anomaly)

orders["isolation_anomaly"] = (predictions == -1).astype(int)

# ==================================================
# EVALUATION
# ==================================================

methods = {
    "Z-Score": orders["zscore_anomaly"],
    "IQR": orders["iqr_anomaly"],
    "Isolation Forest": orders["isolation_anomaly"],
}

results = []

for name, predictions in methods.items():

    results.append(
        {
            "Method": name,
            "Flagged_Count": int(predictions.sum()),
            "True_Positives": int(((predictions == 1) & (y_true == 1)).sum()),
            "Precision": precision_score(y_true, predictions, zero_division=0),
            "Recall": recall_score(y_true, predictions, zero_division=0),
            "F1": f1_score(y_true, predictions, zero_division=0),
        }
    )

results_df = pd.DataFrame(results)

print("\nANOMALY DETECTION RESULTS")
print(results_df.to_string(index=False))

results_df.to_csv("reports/partC_anomaly_results.csv", index=False)

# ==================================================
# TASK 4: ISOLATION FOREST SENSITIVITY ANALYSIS
# ==================================================

contamination_values = [0.005, 0.01, 0.02]

sensitivity_results = []

for contamination in contamination_values:

    model = IsolationForest(
        contamination=contamination,
        random_state=42
    )

    predictions = model.fit_predict(X_anomaly)

    y_pred = (predictions == -1).astype(int)

    sensitivity_results.append({
        "Contamination": contamination,
        "Flagged_Count": int(y_pred.sum()),
        "True_Positives": int(
            ((y_pred == 1) & (y_true == 1)).sum()
        ),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_true, y_pred, zero_division=0
        )
    })

sensitivity_df = pd.DataFrame(sensitivity_results)

print("\nISOLATION FOREST SENSITIVITY RESULTS")
print(sensitivity_df.to_string(index=False))

sensitivity_df.to_csv(
    "reports/partC_anomaly_sensitivity.csv",
    index=False
)

# Check order value skewness
print("\nORDER VALUE SKEWNESS:")
print(orders["order_value_inr"].skew())
