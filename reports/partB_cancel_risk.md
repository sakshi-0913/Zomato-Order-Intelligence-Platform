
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

- Precision: 0.68421
- Recall: 0.08280
- F1: 0.14773
- Confusion matrix: [[2229, 6], [144, 13]]

### Class-weighted logistic regression

- Precision: 0.16691
- Recall: 0.73885
- F1: 0.27230
- Confusion matrix: [[1656, 579], [41, 116]]

Manual precision, recall and F1 assertions passed for both models.

Five-order comparison:

|   Actual |   Predicted_Class |   Predicted_Probability |
|---------:|------------------:|------------------------:|
|        0 |                 0 |              0.0193458  |
|        0 |                 0 |              0.206257   |
|        0 |                 0 |              0.0110924  |
|        0 |                 0 |              0.00745577 |
|        1 |                 1 |              0.529921   |

## 4. Cross-Validation Comparison

Five-fold stratified cross-validation:
shuffle=True, random_state=42.

The same folds were used for all five approaches.
SMOTE was included inside the imbalanced-learn pipeline
and therefore operated only on training folds.

| Model               |   Mean_Precision |   Mean_Recall |   Mean_F1 |   Mean_PR_AUC |   Std_PR_AUC |   Mean_ROC_AUC |
|:--------------------|-----------------:|--------------:|----------:|--------------:|-------------:|---------------:|
| Logistic Regression |         0.49961  |     0.0478984 | 0.0868883 |      0.263461 |    0.0384292 |       0.779886 |
| XGBoost             |         0.169366 |     0.62306   | 0.266136  |      0.262906 |    0.0310314 |       0.776146 |
| SMOTE Logistic      |         0.155788 |     0.698159  | 0.254662  |      0.250148 |    0.0335013 |       0.775499 |
| Weighted Logistic   |         0.15308  |     0.686959  | 0.250277  |      0.249661 |    0.0334388 |       0.77745  |
| Random Forest       |         0.266917 |     0.306819  | 0.284608  |      0.236367 |    0.0277991 |       0.763311 |

Selected model: Logistic Regression

Selection criterion: highest mean cross-validated PR-AUC.

The top two approaches are within one fold standard deviation of each other. This is a near-tie; the first approach is still selected using the highest mean PR-AUC.

## 5. Decision Tree and Pruning

| Tree | Training PR-AUC | Test PR-AUC |
|---|---:|---:|
| Unpruned | 1.00000 | 0.08040 |
| Pruned | 0.20332 | 0.20414 |

Unpruned train-test gap: 0.91960

Pruned train-test gap: -0.00081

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
|   |   |   |--- numeric__avg_prep_min <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__avg_prep_min >  0.05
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
0.10

### Test results at threshold 0.5

### Threshold 0.5

- Precision: 0.68421
- Recall: 0.08280
- F1: 0.14773
- Confusion matrix: [[2229, 6], [144, 13]]
- Business cost: INR 7261.71 per 1,000 orders

### Test results at selected threshold

### Selected threshold

- Precision: 0.21940
- Recall: 0.60510
- F1: 0.32203
- Confusion matrix: [[1897, 338], [62, 95]]
- Business cost: INR 5229.93 per 1,000 orders

The test set was not used to select the threshold.

## 7. SHAP Explanations

Tree-based explanation model: XGBoost.

Global top-five features:

| Feature                       |   Mean_Absolute_SHAP |
|:------------------------------|---------------------:|
| numeric__rider_load           |             0.492036 |
| numeric__order_value_inr      |             0.4518   |
| numeric__distance_km          |             0.451787 |
| categorical__payment_mode_cod |             0.423466 |
| numeric__promo_used           |             0.244354 |

Individual explanations:

### Highest-risk order
- Test row: 2138
- Predicted cancellation probability: 0.95403
- Base value: 0.073928

**Top three SHAP contributions:**
- numeric__rider_load: +0.461883
- numeric__order_value_inr: +0.282506
- numeric__distance_km: +0.930847
- Reconstructed raw margin: 3.032730
- Actual raw margin: 3.032729
- Additivity assertion: PASSED
- Operations explanation: Highest-risk order: Factors increasing cancellation risk: numeric__rider_load, numeric__order_value_inr, numeric__distance_km. Factors reducing risk: none among top three.

### Median-risk order
- Test row: 2270
- Predicted cancellation probability: 0.27676
- Base value: 0.073928

**Top three SHAP contributions:**
- numeric__rider_load: +0.356493
- numeric__order_value_inr: -1.100024
- numeric__distance_km: +0.265172
- Reconstructed raw margin: -0.960601
- Actual raw margin: -0.960601
- Additivity assertion: PASSED
- Operations explanation: Median-risk order: Factors increasing cancellation risk: numeric__rider_load, numeric__distance_km. Factors reducing risk: numeric__order_value_inr.

### Lowest-risk order
- Test row: 1431
- Predicted cancellation probability: 0.00824
- Base value: 0.073928

**Top three SHAP contributions:**
- numeric__rider_load: -1.244977
- numeric__order_value_inr: -0.213887
- numeric__distance_km: -0.489765
- Reconstructed raw margin: -4.790948
- Actual raw margin: -4.790946
- Additivity assertion: PASSED
- Operations explanation: Lowest-risk order: Factors increasing cancellation risk: none among top three. Factors reducing risk: numeric__rider_load, numeric__order_value_inr, numeric__distance_km.


SHAP additivity was asserted against the raw XGBoost
log-odds margin with tolerance 1e-4 for all three orders.

## 8. Saved Artifacts

- models/cancel_pipeline.joblib
- models/cancel_threshold.json
- reports/cancel_cv_results.csv
- reports/cancel_threshold_sweep.csv

Pipeline size: 0.003 MB

The final pipeline begins with feature engineering,
followed by preprocessing and the selected classifier.
