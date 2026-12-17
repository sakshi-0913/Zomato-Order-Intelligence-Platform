# ============================================================
# ZOMATO ORDER INTELLIGENCE PLATFORM
# PART B - STAGE 2: CANCELLATION RISK CLASSIFIER
# Tasks 9 to 16
# ============================================================

import json
import warnings
import joblib
import numpy as np
import pandas as pd
import shap

from pathlib import Path

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
)

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier

from src.features import build_features, make_eta_preprocessor

warnings.filterwarnings("ignore")


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"

REPORT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

TARGET = "cancelled"

FN_COST = 120
FP_COST = 15

RANDOM_STATE = 42

print("\n" + "=" * 65)
print("PART B - STAGE 2: CANCELLATION RISK")
print("=" * 65)


# ============================================================
# 2. LOAD PART A TRAIN AND TEST DATA
# ============================================================

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

assert TARGET in train.columns, "Target cancelled missing from train.csv"
assert TARGET in test.columns, "Target cancelled missing from test.csv"

y_train = train[TARGET].astype(int)
y_test = test[TARGET].astype(int)

assert set(y_train.unique()).issubset({0, 1})
assert set(y_test.unique()).issubset({0, 1})

X_train = train.drop(columns=[TARGET]).copy()
X_test = test.drop(columns=[TARGET]).copy()

# Frequency counts are target-independent.
# Following Stage 1, calculate once from the full training set.
freq_counts = X_train["restaurant_id"].value_counts().to_dict()

print("\nDATASET INFORMATION")
print("-" * 40)
print("Training rows:", len(train))
print("Testing rows:", len(test))
print("Training columns:", train.shape[1])
print("Testing columns:", test.shape[1])


# ============================================================
# TASK 9: FRAMING AND IMBALANCE DIAGNOSTICS
# ============================================================

print("\nTASK 9: CLASS IMBALANCE")
print("-" * 40)

train_counts = y_train.value_counts().sort_index()
test_counts = y_test.value_counts().sort_index()

positive_rate = y_train.mean()

print("Positive class: cancelled = 1")
print("Negative class: cancelled = 0")

print("\nTraining class counts:")
print(train_counts)

print("\nTesting class counts:")
print(test_counts)

dummy_accuracy = (y_test == 0).mean()

no_skill_pr_auc = positive_rate

print("\nNever-cancelled dummy accuracy:", round(dummy_accuracy, 4))

print("No-skill PR-AUC:", round(no_skill_pr_auc, 4))

print("""
Accuracy is misleading because a classifier can achieve high
accuracy by predicting the majority non-cancelled class while
missing most actual cancellations. ROC-AUC can appear optimistic
under severe imbalance because it considers the false-positive
rate relative to the large negative class; precision-recall AUC
focuses on positive-class detection and the precision-recall tradeoff.
""")


# ============================================================
# TASK 10: LEAKAGE AUDIT
# ============================================================

print("\nTASK 10: LEAKAGE AUDIT")
print("-" * 40)

# Deliberately leaky demonstration.
# These two variables are not available at order time.

leak_features = ["refund_issued", "delivery_time_min"]

leak_demo = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000)),
    ]
)

leak_demo.fit(train[leak_features], y_train)

leak_probabilities = leak_demo.predict_proba(test[leak_features])[:, 1]

leak_auc = roc_auc_score(y_test, leak_probabilities)

print("Leaky model features:", leak_features)
print("Leaky test ROC-AUC:", round(leak_auc, 5))

# Leakage explanations:
# refund_issued: recorded after order outcome.
# delivery_time_min: realised delivery duration, unavailable at order time.

leakage_register = [
    ("order_id", "Unique identifier; not a predictive input."),
    ("customer_id", "Identifier; customer profile is not joined in Stage 1."),
    (
        "prep_time_min",
        "Excluded: actual preparation duration is not reliably known at order time.",
    ),
    (
        "delivery_time_min",
        "Excluded: realised delivery-time target from Stage 1; unavailable at order time.",
    ),
    ("cancelled", "Excluded: this is the classification target."),
    ("refund_issued", "Excluded: recorded after the order outcome."),
]

print("\nLEAKAGE REGISTER")

for column, reason in leakage_register:
    print(f"{column}: {reason}")

print("\nAvailability decisions:")
print("prep_time_min: EXCLUDED")
print("rider_load: KEPT - current assigned rider load is available at order time.")


# ============================================================
# SHARED PIPELINE FACTORY
# ============================================================


def make_cancel_pipeline(model, freq_counts, linear=True, use_smote=False):
    """
    Feature engineering is the FIRST pipeline step,
    matching the Stage 1 design.

    Preprocessing is fitted only on the training fold.
    SMOTE, when enabled, operates only on transformed
    training-fold data.
    """

    steps = [
        (
            "feature_engineering",
            FunctionTransformer(
                build_features, kw_args={"freq_counts": freq_counts}, validate=False
            ),
        ),
        ("preprocessing", make_eta_preprocessor(linear=linear)),
    ]

    if use_smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))

    steps.append(("model", model))

    return ImbPipeline(steps)


# ============================================================
# SHARED METRIC FUNCTIONS
# ============================================================


def calculate_metrics(y_true, predictions, probabilities):

    cm = confusion_matrix(y_true, predictions, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()

    precision = precision_score(y_true, predictions, zero_division=0)

    recall = recall_score(y_true, predictions, zero_division=0)

    f1 = f1_score(y_true, predictions, zero_division=0)

    pr_auc = average_precision_score(y_true, probabilities)

    roc_auc = roc_auc_score(y_true, probabilities)

    return {
        "confusion_matrix": cm,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
    }


def print_classification_results(title, metrics):

    print("\n" + title)
    print("-" * 45)

    print("Confusion Matrix:")
    print(metrics["confusion_matrix"])

    print("Precision:", round(metrics["precision"], 5))
    print("Recall:", round(metrics["recall"], 5))
    print("F1:", round(metrics["f1"], 5))


# ============================================================
# TASK 11: LOGISTIC REGRESSION
# ============================================================

print("\nTASK 11: LOGISTIC REGRESSION")
print("-" * 45)

default_logistic = make_cancel_pipeline(
    LogisticRegression(max_iter=2000), freq_counts, linear=True
)

weighted_logistic = make_cancel_pipeline(
    LogisticRegression(max_iter=2000, class_weight="balanced"), freq_counts, linear=True
)

default_logistic.fit(X_train, y_train)

weighted_logistic.fit(X_train, y_train)

# Default logistic predictions
default_prob = default_logistic.predict_proba(X_test)[:, 1]
default_pred = (default_prob >= 0.5).astype(int)

default_metrics = calculate_metrics(y_test, default_pred, default_prob)

print_classification_results("DEFAULT LOGISTIC REGRESSION", default_metrics)

# Class-weighted logistic predictions
weighted_prob = weighted_logistic.predict_proba(X_test)[:, 1]
weighted_pred = (weighted_prob >= 0.5).astype(int)

weighted_metrics = calculate_metrics(y_test, weighted_pred, weighted_prob)

print_classification_results("CLASS-WEIGHTED LOGISTIC REGRESSION", weighted_metrics)


# ------------------------------------------------------------
# Five test orders: predictions versus probabilities
# ------------------------------------------------------------

comparison = pd.DataFrame(
    {
        "Actual": y_test.iloc[:5].values,
        "Predicted_Class": default_pred[:5],
        "Predicted_Probability": default_prob[:5],
    }
)

print("\nFIVE TEST ORDER PREDICTIONS")
print(comparison.to_string(index=False))


# ------------------------------------------------------------
# Manual metric verification
# ------------------------------------------------------------


def verify_metrics_by_hand(metrics, label):

    tn = metrics["TN"]
    fp = metrics["FP"]
    fn = metrics["FN"]
    tp = metrics["TP"]

    manual_precision = tp / (tp + fp) if tp + fp else 0

    manual_recall = tp / (tp + fn) if tp + fn else 0

    manual_f1 = (
        2 * manual_precision * manual_recall / (manual_precision + manual_recall)
        if manual_precision + manual_recall
        else 0
    )

    assert np.isclose(manual_precision, metrics["precision"])

    assert np.isclose(manual_recall, metrics["recall"])

    assert np.isclose(manual_f1, metrics["f1"])

    print(f"\n{label}: MANUAL METRIC ASSERTIONS PASSED")
    print("Manual precision:", round(manual_precision, 5))
    print("Manual recall:", round(manual_recall, 5))
    print("Manual F1:", round(manual_f1, 5))


verify_metrics_by_hand(default_metrics, "Default logistic")

verify_metrics_by_hand(weighted_metrics, "Weighted logistic")


# ============================================================
# TASK 12: STRATIFIED 5-FOLD CROSS-VALIDATION
# ============================================================

print("\nTASK 12: CROSS-VALIDATION")
print("-" * 50)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Materialize once: identical folds for all five approaches.
folds = list(cv.split(X_train, y_train))


def get_model(name, y_fold_train):

    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000)

    elif name == "Weighted Logistic":
        return LogisticRegression(max_iter=2000, class_weight="balanced")

    elif name == "SMOTE Logistic":
        return LogisticRegression(max_iter=2000)

    elif name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

    elif name == "XGBoost":

        negatives = (y_fold_train == 0).sum()
        positives = (y_fold_train == 1).sum()

        ratio = negatives / positives

        return XGBClassifier(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=ratio,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )

    raise ValueError("Unknown model: " + name)


approaches = [
    "Logistic Regression",
    "Weighted Logistic",
    "SMOTE Logistic",
    "Random Forest",
    "XGBoost",
]

cv_results = []
oof_predictions = {}

for approach in approaches:

    print(f"\nEvaluating: {approach}")

    fold_metrics = []

    # Out-of-fold probabilities for threshold tuning.
    oof_prob = np.zeros(len(X_train))

    for fold_number, (train_idx, val_idx) in enumerate(folds, start=1):

        X_fold_train = X_train.iloc[train_idx]
        X_fold_val = X_train.iloc[val_idx]

        y_fold_train = y_train.iloc[train_idx]
        y_fold_val = y_train.iloc[val_idx]

        model = get_model(approach, y_fold_train)

        pipeline = make_cancel_pipeline(
            model=model,
            freq_counts=freq_counts,
            linear=approach
            in ["Logistic Regression", "Weighted Logistic", "SMOTE Logistic"],
            use_smote=(approach == "SMOTE Logistic"),
        )

        # SMOTE is applied only inside this training-fold pipeline.
        # Validation data is never resampled.
        pipeline.fit(X_fold_train, y_fold_train)

        probabilities = pipeline.predict_proba(X_fold_val)[:, 1]

        predictions = (probabilities >= 0.5).astype(int)

        oof_prob[val_idx] = probabilities

        metrics = calculate_metrics(y_fold_val, predictions, probabilities)

        fold_metrics.append(metrics)

        print(
            f"Fold {fold_number}: "
            f"PR-AUC={metrics['pr_auc']:.4f}, "
            f"ROC-AUC={metrics['roc_auc']:.4f}"
        )

    oof_predictions[approach] = oof_prob

    row = {
        "Model": approach,
        "Mean_Precision": np.mean([m["precision"] for m in fold_metrics]),
        "Mean_Recall": np.mean([m["recall"] for m in fold_metrics]),
        "Mean_F1": np.mean([m["f1"] for m in fold_metrics]),
        "Mean_PR_AUC": np.mean([m["pr_auc"] for m in fold_metrics]),
        "Std_PR_AUC": np.std([m["pr_auc"] for m in fold_metrics], ddof=1),
        "Mean_ROC_AUC": np.mean([m["roc_auc"] for m in fold_metrics]),
    }

    cv_results.append(row)


cv_df = pd.DataFrame(cv_results)

cv_df = cv_df.sort_values("Mean_PR_AUC", ascending=False).reset_index(drop=True)

print("\nCROSS-VALIDATION COMPARISON")
print(cv_df.to_string(index=False))

cv_df.to_csv(REPORT_DIR / "cancel_cv_results.csv", index=False)


# ------------------------------------------------------------
# Select model by mean cross-validated PR-AUC
# ------------------------------------------------------------

best_approach = cv_df.iloc[0]["Model"]

best_pr_auc = cv_df.iloc[0]["Mean_PR_AUC"]
best_std = cv_df.iloc[0]["Std_PR_AUC"]

print("\nBEST CANCELLATION MODEL")
print("-----------------------")
print("Selected:", best_approach)
print("Mean PR-AUC:", round(best_pr_auc, 5))

if len(cv_df) > 1:

    second_mean = cv_df.iloc[1]["Mean_PR_AUC"]

    second_std = cv_df.iloc[1]["Std_PR_AUC"]

    near_tie_limit = max(best_std, second_std)

    difference = abs(best_pr_auc - second_mean)

    if difference < near_tie_limit:

        near_tie_text = (
            "The top two approaches are within one fold standard "
            "deviation of each other. This is a near-tie; the first "
            "approach is still selected using the highest mean PR-AUC."
        )

    else:

        near_tie_text = (
            "The top approach has a mean PR-AUC advantage exceeding "
            "one fold standard deviation of the top approaches."
        )

else:
    near_tie_text = "Only one model was available."


print(near_tie_text)


# ============================================================
# TASK 13: DECISION TREE AND PRUNING
# ============================================================

print("\nTASK 13: DECISION TREE")
print("-" * 45)


def make_tree_pipeline(max_depth=None, min_samples_leaf=1):

    tree_model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=42,
    )

    return make_cancel_pipeline(tree_model, freq_counts, linear=False)


# Unpruned decision tree
unpruned_tree = make_tree_pipeline(max_depth=None, min_samples_leaf=1)

unpruned_tree.fit(X_train, y_train)

tree_train_prob = unpruned_tree.predict_proba(X_train)[:, 1]

tree_test_prob = unpruned_tree.predict_proba(X_test)[:, 1]

unpruned_train_pr = average_precision_score(y_train, tree_train_prob)

unpruned_test_pr = average_precision_score(y_test, tree_test_prob)

print("Unpruned tree training PR-AUC:", round(unpruned_train_pr, 5))

print("Unpruned tree testing PR-AUC:", round(unpruned_test_pr, 5))


# Pruned tree
pruned_tree = make_tree_pipeline(max_depth=4, min_samples_leaf=50)

pruned_tree.fit(X_train, y_train)

pruned_train_prob = pruned_tree.predict_proba(X_train)[:, 1]

pruned_test_prob = pruned_tree.predict_proba(X_test)[:, 1]

pruned_train_pr = average_precision_score(y_train, pruned_train_prob)

pruned_test_pr = average_precision_score(y_test, pruned_test_prob)

print("\nPruned tree training PR-AUC:", round(pruned_train_pr, 5))

print("Pruned tree testing PR-AUC:", round(pruned_test_pr, 5))

unpruned_gap = unpruned_train_pr - unpruned_test_pr

pruned_gap = pruned_train_pr - pruned_test_pr

print("\nUnpruned train-test gap:", round(unpruned_gap, 5))
print("Pruned train-test gap:", round(pruned_gap, 5))


# ------------------------------------------------------------
# Root Gini impurity: manual calculation
# ------------------------------------------------------------

root_model = unpruned_tree.named_steps["model"]

class_counts = y_train.value_counts().sort_index().values

class_proportions = class_counts / class_counts.sum()

manual_gini = 1 - np.sum(class_proportions**2)

library_gini = root_model.tree_.impurity[0]

assert np.isclose(manual_gini, library_gini, atol=1e-9)

print("\nROOT GINI VERIFICATION")
print("Manual Gini:", manual_gini)
print("Library Gini:", library_gini)
print("Root Gini assertion PASSED!")


# ------------------------------------------------------------
# Export pruned tree rules, maximum depth 4
# ------------------------------------------------------------

tree_preprocessor = pruned_tree.named_steps["preprocessing"]

tree_feature_names = tree_preprocessor.get_feature_names_out()

pruned_model = pruned_tree.named_steps["model"]

tree_rules = export_text(
    pruned_model, feature_names=list(tree_feature_names), max_depth=4
)

print("\nPRUNED DECISION TREE RULES")
print(tree_rules)


# ============================================================
# TASK 14: BUSINESS-COST THRESHOLD TUNING
# ============================================================

print("\nTASK 14: BUSINESS COST THRESHOLD")
print("-" * 50)


def business_cost(y_true, predictions):

    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()

    cost = FN_COST * fn + FP_COST * fp

    cost_per_1000 = (cost / len(y_true)) * 1000

    return cost_per_1000


# Threshold tuning uses ONLY training OOF probabilities.
selected_oof_prob = oof_predictions[best_approach]

thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)

cost_results = []

for threshold in thresholds:

    predictions = (selected_oof_prob >= threshold).astype(int)

    cost = business_cost(y_train, predictions)

    cost_results.append({"Threshold": threshold, "Cost_INR_per_1000": cost})


cost_df = pd.DataFrame(cost_results)

best_cost_row = cost_df.loc[cost_df["Cost_INR_per_1000"].idxmin()]

best_threshold = float(best_cost_row["Threshold"])

print("Selected model:", best_approach)
print("Best threshold:", best_threshold)
print("Minimum OOF cost per 1000 orders:", round(best_cost_row["Cost_INR_per_1000"], 2))

cost_df.to_csv(REPORT_DIR / "cancel_threshold_sweep.csv", index=False)


# ------------------------------------------------------------
# Fit chosen model on complete training set
# ------------------------------------------------------------

final_model = get_model(best_approach, y_train)

final_pipeline = make_cancel_pipeline(
    model=final_model,
    freq_counts=freq_counts,
    linear=best_approach
    in ["Logistic Regression", "Weighted Logistic", "SMOTE Logistic"],
    use_smote=(best_approach == "SMOTE Logistic"),
)

final_pipeline.fit(X_train, y_train)

# Final test probabilities
final_test_prob = final_pipeline.predict_proba(X_test)[:, 1]


def evaluate_threshold(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    metrics = calculate_metrics(y_true, predictions, probabilities)

    cost = business_cost(y_true, predictions)

    return predictions, metrics, cost


pred_05, metrics_05, cost_05 = evaluate_threshold(y_test, final_test_prob, 0.5)

pred_best, metrics_best, cost_best = evaluate_threshold(
    y_test, final_test_prob, best_threshold
)

print("\nTEST RESULTS AT DEFAULT THRESHOLD 0.5")
print_classification_results("Threshold 0.5", metrics_05)
print("Cost INR per 1000:", round(cost_05, 2))

print("\nTEST RESULTS AT OPTIMIZED THRESHOLD")
print_classification_results(f"Threshold {best_threshold}", metrics_best)
print("Cost INR per 1000:", round(cost_best, 2))


# Save selected threshold
threshold_path = MODEL_DIR / "cancel_threshold.json"

with open(threshold_path, "w", encoding="utf-8") as f:

    json.dump(
        {
            "threshold": best_threshold,
            "model": best_approach,
            "false_negative_cost_inr": FN_COST,
            "false_positive_cost_inr": FP_COST,
        },
        f,
        indent=4,
    )

print("\nThreshold saved:", threshold_path)


# ============================================================
# TASK 15: SHAP EXPLANATIONS
# ============================================================

print("\nTASK 15: SHAP EXPLANATIONS")
print("-" * 45)

# XGBoost is used for SHAP even when another approach
# wins the cross-validation comparison.

if best_approach == "XGBoost":

    shap_pipeline = final_pipeline

else:

    negatives = (y_train == 0).sum()
    positives = (y_train == 1).sum()

    shap_xgb = XGBClassifier(
        n_estimators=250,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=negatives / positives,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    shap_pipeline = make_cancel_pipeline(shap_xgb, freq_counts, linear=False)

    shap_pipeline.fit(X_train, y_train)


# Transform test data using fitted preprocessing
X_test_features = shap_pipeline.named_steps["feature_engineering"].transform(X_test)

X_test_transformed = shap_pipeline.named_steps["preprocessing"].transform(
    X_test_features
)

# Use dense data for SHAP calculations
if hasattr(X_test_transformed, "toarray"):
    X_shap = X_test_transformed.toarray()
else:
    X_shap = np.asarray(X_test_transformed)

xgb_model = shap_pipeline.named_steps["model"]

explainer = shap.TreeExplainer(xgb_model)

shap_values = explainer.shap_values(X_shap)

# Handle SHAP versions that return a class dimension.
if isinstance(shap_values, list):
    shap_values = shap_values[-1]

shap_values = np.asarray(shap_values)

if shap_values.ndim == 3:
    shap_values = shap_values[:, :, -1]

base_value = np.asarray(explainer.expected_value).reshape(-1)[-1]

# Raw XGBoost output = log-odds margin
raw_margin = xgb_model.predict(X_shap, output_margin=True)

# Global SHAP importance
mean_abs_shap = np.abs(shap_values).mean(axis=0)

feature_names = shap_pipeline.named_steps["preprocessing"].get_feature_names_out()

importance_df = pd.DataFrame(
    {"Feature": feature_names, "Mean_Absolute_SHAP": mean_abs_shap}
)

importance_df = importance_df.sort_values(
    "Mean_Absolute_SHAP", ascending=False
).reset_index(drop=True)

top_five = importance_df.head(5)

print("\nGLOBAL TOP FIVE SHAP FEATURES")
print(top_five.to_string(index=False))

top_three_features = top_five["Feature"].head(3).tolist()

# Select highest, median and lowest predicted-risk test orders.
shap_probabilities = shap_pipeline.predict_proba(X_test)[:, 1]

risk_order = np.argsort(shap_probabilities)

selected_indices = [
    int(risk_order[-1]),
    int(risk_order[len(risk_order) // 2]),
    int(risk_order[0]),
]

order_labels = ["Highest-risk order", "Median-risk order", "Lowest-risk order"]

print("\nTHREE INDIVIDUAL ORDER EXPLANATIONS")

shap_order_explanations = []
shap_order_report = []

for label, idx in zip(order_labels, selected_indices):

    values = shap_values[idx]

    # Numerical additivity check against raw margin.
    reconstructed_margin = base_value + np.sum(values)

    assert np.isclose(
        reconstructed_margin, raw_margin[idx], atol=1e-4
    ), f"SHAP additivity failed for {label}"

    print("\n" + label)
    print("Test row:", idx)
    print("Predicted risk:", round(shap_probabilities[idx], 5))
    print("Base value:", round(float(base_value), 6))

    contributions = []

    for feature in top_three_features:

        feature_index = list(feature_names).index(feature)

        contribution = float(values[feature_index])

        contributions.append({"feature": feature, "contribution": contribution})

        print(feature, ":", round(contribution, 6))

    print("Reconstructed raw margin:", round(float(reconstructed_margin), 6))

    print("Actual raw margin:", round(float(raw_margin[idx]), 6))

    print("SHAP additivity assertion PASSED!")

    positive_factors = [
        item["feature"] for item in contributions if item["contribution"] > 0
    ]

    negative_factors = [
        item["feature"] for item in contributions if item["contribution"] < 0
    ]

    explanation = (
        f"{label}: "
        f"Factors increasing cancellation risk: "
        f"{', '.join(positive_factors) or 'none among top three'}. "
        f"Factors reducing risk: "
        f"{', '.join(negative_factors) or 'none among top three'}."
    )

    print("Operations explanation:", explanation)

    shap_order_explanations.append(explanation)
    detail = [
        f"### {label}",
        f"- Test row: {idx}",
        f"- Predicted cancellation probability: {shap_probabilities[idx]:.5f}",
        f"- Base value: {float(base_value):.6f}",
        "",
        "**Top three SHAP contributions:**",
    ]

    for item in contributions:
        detail.append(f"- {item['feature']}: {item['contribution']:+.6f}")

    detail.extend(
        [
            f"- Reconstructed raw margin: {reconstructed_margin:.6f}",
            f"- Actual raw margin: {raw_margin[idx]:.6f}",
            "- Additivity assertion: PASSED",
            f"- Operations explanation: {explanation}",
            "",
        ]
    )

    shap_order_report.append("\n".join(detail))


# ============================================================
# TASK 16: SAVE FINAL PIPELINE
# ============================================================

print("\nTASK 16: SAVE FINAL MODEL")
print("-" * 45)

pipeline_path = MODEL_DIR / "cancel_pipeline.joblib"

joblib.dump(final_pipeline, pipeline_path, compress=3)

model_size_mb = pipeline_path.stat().st_size / (1024 * 1024)

print("Pipeline saved:", pipeline_path)
print("Pipeline size MB:", round(model_size_mb, 3))

assert pipeline_path.exists()
assert threshold_path.exists()

if model_size_mb >= 25:
    print("WARNING: Model exceeds 25 MB.")
else:
    print("Model size requirement PASSED!")


# ============================================================
# GENERATE FINAL REPORT
# ============================================================


def metrics_text(name, metrics, cost=None):

    text = [
        f"### {name}",
        "",
        f"- Precision: {metrics['precision']:.5f}",
        f"- Recall: {metrics['recall']:.5f}",
        f"- F1: {metrics['f1']:.5f}",
        f"- Confusion matrix: {metrics['confusion_matrix'].tolist()}",
    ]

    if cost is not None:
        text.append(f"- Business cost: INR {cost:.2f} per 1,000 orders")

    return "\n".join(text)


comparison_table = comparison.to_markdown(index=False)
report = f"""
# Part B - Stage 2: Cancellation Risk Classifier

## 1. Problem Framing and Imbalance

Positive class: cancelled = 1.

Business objective: Predict cancellation risk at order time
so that operations can proactively confirm risky orders.

Training class counts:

{train_counts.to_string()}

Testing class counts:

{test_counts.to_string()}

- Never-cancelled dummy accuracy: {dummy_accuracy:.5f}
- No-skill PR-AUC: {no_skill_pr_auc:.5f}

Accuracy is misleading because the positive class is rare.
ROC-AUC can obscure poor positive-class retrieval.
Precision-recall AUC is preferred because it directly
evaluates precision and recall for cancellations.

## 2. Leakage Audit

- Leaky logistic regression test ROC-AUC: {leak_auc:.5f}

The demonstration deliberately includes refund_issued and
delivery_time_min. Both are unavailable at order time.
They are excluded from all subsequent leak-free models.

| Excluded column | Reason |
|---|---|
| order_id | Unique identifier |
| customer_id | Identifier; no customer profile joined |
| prep_time_min | Not reliably available at order time |
| delivery_time_min | Realised delivery duration; post-outcome |
| cancelled | Classification target |
| refund_issued | Recorded after order outcome |

rider_load is retained because the current assigned rider load
is treated as observable at order time, consistently with
the Stage 1 feature set.

Restaurant frequency counts use the training set only and
are target-independent.

## 3. Logistic Regression

{metrics_text("Default logistic regression", default_metrics)}

{metrics_text("Class-weighted logistic regression", weighted_metrics)}

Manual precision, recall and F1 assertions passed for both models.

Five-order comparison:

{comparison_table}

## 4. Cross-Validation Comparison

Five-fold stratified cross-validation:
shuffle=True, random_state=42.

The same folds were used for all five approaches.
SMOTE was included inside the imbalanced-learn pipeline
and therefore operated only on training folds.

{cv_df.to_markdown(index=False)}

Selected model: {best_approach}

Selection criterion: highest mean cross-validated PR-AUC.

{near_tie_text}

## 5. Decision Tree and Pruning

| Tree | Training PR-AUC | Test PR-AUC |
|---|---:|---:|
| Unpruned | {unpruned_train_pr:.5f} | {unpruned_test_pr:.5f} |
| Pruned | {pruned_train_pr:.5f} | {pruned_test_pr:.5f} |

Unpruned train-test gap: {unpruned_gap:.5f}

Pruned train-test gap: {pruned_gap:.5f}

Root Gini impurity, calculated manually: {manual_gini:.10f}

Root Gini impurity, sklearn: {library_gini:.10f}

The root Gini assertion passed.

### Pruned Tree Rules

```text
{tree_rules}
```

## 6. Business-Cost Threshold Tuning

False negative cost: INR {FN_COST}

False positive cost: INR {FP_COST}

Thresholds swept from 0.05 to 0.95 in steps of 0.01.

Threshold selected using training out-of-fold probabilities:
{best_threshold:.2f}

### Test results at threshold 0.5

{metrics_text("Threshold 0.5", metrics_05, cost_05)}

### Test results at selected threshold

{metrics_text("Selected threshold", metrics_best, cost_best)}

The test set was not used to select the threshold.

## 7. SHAP Explanations

Tree-based explanation model: XGBoost.

Global top-five features:

{top_five.to_markdown(index=False)}

Individual explanations:

{chr(10).join(shap_order_report)}

SHAP additivity was asserted against the raw XGBoost
log-odds margin with tolerance 1e-4 for all three orders.

## 8. Saved Artifacts

- models/cancel_pipeline.joblib
- models/cancel_threshold.json
- reports/cancel_cv_results.csv
- reports/cancel_threshold_sweep.csv

Pipeline size: {model_size_mb:.3f} MB

The final pipeline begins with feature engineering,
followed by preprocessing and the selected classifier.
"""

report_path = REPORT_DIR / "partB_cancel_risk.md"

report_path.write_text(report, encoding="utf-8")

print("\n" + "=" * 65)
print("STAGE 2 EXECUTION COMPLETED")
print("=" * 65)

print("Best model:", best_approach)
print("Selected threshold:", best_threshold)
print("Test PR-AUC:", round(metrics_best["pr_auc"], 5))
print("Test cost per 1000:", round(cost_best, 2))

print("\nGenerated files:")
print("reports/partB_cancel_risk.md")
print("reports/cancel_cv_results.csv")
print("reports/cancel_threshold_sweep.csv")
print("models/cancel_pipeline.joblib")
print("models/cancel_threshold.json")

print("\nALL STAGE 2 TASKS EXECUTED!")
