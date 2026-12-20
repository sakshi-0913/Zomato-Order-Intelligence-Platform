
# Model Card: Order Cancellation Risk Prediction

## 1. Model Overview
- **Project:** Zomato Order Intelligence Platform
- **Model Name:** Cancellation Risk Classifier
- **Task:** Binary Classification
- **Objective:** Predict whether an order is likely to be cancelled.
- **Positive Class:** Cancelled (1)
- **Negative Class:** Not Cancelled (0)
- **Selected Model:** XGBoost Classifier
- **Model Artifact:** `models/cancel_pipeline.joblib`

## 2. Intended Use
The model estimates cancellation risk for food delivery orders. It can help operations teams identify potentially risky orders and prioritise appropriate support or intervention.

## 3. Model Selection
Multiple classification models were evaluated using cross-validation. XGBoost was selected because it achieved the highest mean cross-validated PR-AUC among the evaluated candidates.

## 4. Class Imbalance
The target variable is imbalanced:
- Not Cancelled (0): 8,942 training observations
- Cancelled (1): 626 training observations

The no-skill PR-AUC baseline is approximately 0.06543. Therefore, PR-AUC is an important evaluation metric for this imbalanced classification task.

## 5. Evaluation Approach
- Cross-validation was used for model comparison.
- The final model was evaluated on the untouched test dataset.
- The positive class represents cancelled orders.
- Leakage-prone features were excluded from model training.

## 6. Decision Threshold
The classification threshold is stored in:

`models/cancel_threshold.json`

The threshold is selected based on the project's validation and business-cost evaluation. Predictions should be interpreted as risk estimates rather than certain cancellation outcomes.

## 7. Limitations and Risks
- Cancellation behaviour may change over time.
- Class imbalance can affect precision and recall.
- False positives may cause unnecessary operational interventions.
- False negatives may result in missed opportunities to prevent cancellations.
- Predictions depend on the quality and availability of input data.

## 8. Responsible AI Considerations
- Use risk predictions to support human decisions, not replace them.
- Monitor precision, recall and PR-AUC over time.
- Review performance across cities.
- Avoid unfairly penalising customers or delivery partners based only on model predictions.
- Monitor input data quality and model drift.

## 9. Model Artifact
- **Pipeline:** `models/cancel_pipeline.joblib`
- **Neural Network Challenger:** `models/cancel_mlp.pt`
- **Threshold Configuration:** `models/cancel_threshold.json`
- **Selected Algorithm:** XGBoost Classifier

## 10. Conclusion
The XGBoost classifier was selected based on cross-validated PR-AUC performance. It provides a data-driven estimate of order cancellation risk. Its predictions should be monitored regularly and used with appropriate operational judgement.
