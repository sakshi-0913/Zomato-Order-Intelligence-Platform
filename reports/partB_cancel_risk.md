
# Part B - Stage 2: Cancellation Risk Classifier

## 1. Problem Framing and Imbalance

Positive class: cancelled = 1.

Business objective: Predict cancellation risk at order time
so that operations can proactively confirm risky orders.

Training class counts:

cancelled
0    8942
1     626

Testing class counts:

cancelled
0    2235
1     157

- Never-cancelled dummy accuracy: 0.93436
- No-skill PR-AUC: 0.06543

Accuracy is misleading because the positive class is rare.
ROC-AUC can obscure poor positive-class retrieval.
Precision-recall AUC is preferred because it directly
evaluates precision and recall for cancellations.

## 2. Leakage Audit

- Leaky logistic regression test ROC-AUC: 0.99750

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

### Default logistic regression

- Precision: 0.65000
- Recall: 0.08280
- F1: 0.14689
- Confusion matrix: [[2228, 7], [144, 13]]

### Class-weighted logistic regression

- Precision: 0.16667
- Recall: 0.73885
- F1: 0.27198
- Confusion matrix: [[1655, 580], [41, 116]]

Manual precision, recall and F1 assertions passed for both models.

Five-order comparison:

|   Actual |   Predicted_Class |   Predicted_Probability |
|---------:|------------------:|------------------------:|
|        0 |                 0 |              0.0193202  |
|        0 |                 0 |              0.20486    |
|        0 |                 0 |              0.0112223  |
|        0 |                 0 |              0.00751704 |
|        1 |                 1 |              0.529983   |

## 4. Cross-Validation Comparison

Five-fold stratified cross-validation:
shuffle=True, random_state=42.

The same folds were used for all five approaches.
SMOTE was included inside the imbalanced-learn pipeline
and therefore operated only on training folds.

| Model               |   Mean_Precision |   Mean_Recall |   Mean_F1 |   Mean_PR_AUC |   Std_PR_AUC |   Mean_ROC_AUC |
|:--------------------|-----------------:|--------------:|----------:|--------------:|-------------:|---------------:|
| XGBoost             |         0.171007 |     0.624648  | 0.268315  |      0.263972 |    0.0297297 |       0.777779 |
| Logistic Regression |         0.49461  |     0.0494984 | 0.0896285 |      0.261577 |    0.0391422 |       0.77802  |
| SMOTE Logistic      |         0.155135 |     0.691759  | 0.253349  |      0.249318 |    0.035576  |       0.774591 |
| Weighted Logistic   |         0.152802 |     0.685359  | 0.249798  |      0.248546 |    0.0351721 |       0.776708 |
| Random Forest       |         0.266891 |     0.308381  | 0.285683  |      0.233355 |    0.0285986 |       0.76373  |

Selected model: XGBoost

Selection criterion: highest mean cross-validated PR-AUC.

The top two approaches are within one fold standard deviation of each other. This is a near-tie; the first approach is still selected using the highest mean PR-AUC.

## 5. Decision Tree and Pruning

| Tree | Training PR-AUC | Test PR-AUC |
|---|---:|---:|
| Unpruned | 1.00000 | 0.08548 |
| Pruned | 0.20332 | 0.20712 |

Unpruned train-test gap: 0.91452

Pruned train-test gap: -0.00380

Root Gini impurity, calculated manually: 0.1222916096

Root Gini impurity, sklearn: 0.1222916096

The root Gini assertion passed.

### Pruned Tree Rules

```text
|--- numeric__distance_km <= 1.52
|   |--- categorical__payment_mode_cod <= 0.50
|   |   |--- numeric__order_value_inr <= 0.02
|   |   |   |--- numeric__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  0.02
|   |   |   |--- numeric__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- categorical__payment_mode_cod >  0.50
|   |   |--- numeric__rider_load <= 1.78
|   |   |   |--- numeric__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- numeric__rider_load >  1.78
|   |   |   |--- class: 0
|--- numeric__distance_km >  1.52
|   |--- numeric__rider_load <= 0.36
|   |   |--- categorical__payment_mode_cod <= 0.50
|   |   |   |--- numeric__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- categorical__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- numeric__rider_load >  0.36
|   |   |--- numeric__order_value_inr <= -0.16
|   |   |   |--- numeric__distance_km <= 2.19
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__distance_km >  2.19
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  -0.16
|   |   |   |--- numeric__hour <= -0.76
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__hour >  -0.76
|   |   |   |   |--- class: 0

```

## 6. Business-Cost Threshold Tuning

False negative cost: INR 120

False positive cost: INR 15

Thresholds swept from 0.05 to 0.95 in steps of 0.01.

Threshold selected using training out-of-fold probabilities:
0.58

### Test results at threshold 0.5

### Threshold 0.5

- Precision: 0.17923
- Recall: 0.68153
- F1: 0.28382
- Confusion matrix: [[1745, 490], [50, 107]]
- Business cost: INR 5581.10 per 1,000 orders

### Test results at selected threshold

### Selected threshold

- Precision: 0.21364
- Recall: 0.59873
- F1: 0.31491
- Confusion matrix: [[1889, 346], [63, 94]]
- Business cost: INR 5330.27 per 1,000 orders

The test set was not used to select the threshold.

## 7. SHAP Explanations

Tree-based explanation model: XGBoost.

Global top-five features:

| Feature                       |   Mean_Absolute_SHAP |
|:------------------------------|---------------------:|
| numeric__rider_load           |             0.48432  |
| numeric__distance_km          |             0.456084 |
| numeric__order_value_inr      |             0.439459 |
| categorical__payment_mode_cod |             0.425431 |
| numeric__promo_used           |             0.24535  |

Individual explanations:

### Highest-risk order
- Test row: 2138
- Predicted cancellation probability: 0.95487
- Base value: 0.077043

**Top three SHAP contributions:**
- numeric__rider_load: +0.452711
- numeric__distance_km: +0.895123
- numeric__order_value_inr: +0.286547
- Reconstructed raw margin: 3.052095
- Actual raw margin: 3.052094
- Additivity assertion: PASSED
- Operations explanation: Highest-risk order: Factors increasing cancellation risk: numeric__rider_load, numeric__distance_km, numeric__order_value_inr. Factors reducing risk: none among top three.

### Median-risk order
- Test row: 1931
- Predicted cancellation probability: 0.27955
- Base value: 0.077043

**Top three SHAP contributions:**
- numeric__rider_load: -0.485370
- numeric__distance_km: +1.146020
- numeric__order_value_inr: -0.108422
- Reconstructed raw margin: -0.946708
- Actual raw margin: -0.946709
- Additivity assertion: PASSED
- Operations explanation: Median-risk order: Factors increasing cancellation risk: numeric__distance_km. Factors reducing risk: numeric__rider_load, numeric__order_value_inr.

### Lowest-risk order
- Test row: 1431
- Predicted cancellation probability: 0.01023
- Base value: 0.077043

**Top three SHAP contributions:**
- numeric__rider_load: -1.148913
- numeric__distance_km: -0.504147
- numeric__order_value_inr: -0.146937
- Reconstructed raw margin: -4.572072
- Actual raw margin: -4.572072
- Additivity assertion: PASSED
- Operations explanation: Lowest-risk order: Factors increasing cancellation risk: none among top three. Factors reducing risk: numeric__rider_load, numeric__distance_km, numeric__order_value_inr.


SHAP additivity was asserted against the raw XGBoost
log-odds margin with tolerance 1e-4 for all three orders.

## 8. Saved Artifacts

- models/cancel_pipeline.joblib
- models/cancel_threshold.json
- reports/cancel_cv_results.csv
- reports/cancel_threshold_sweep.csv

Pipeline size: 0.062 MB

The final pipeline begins with feature engineering,
followed by preprocessing and the selected classifier.
