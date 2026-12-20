
# Part B - ETA Prediction Model

## 1. Problem Framing

Business objective:
Provide customers with reliable delivery-time estimates.

- Target: delivery_time_min
- Problem: Supervised Machine Learning - Regression
- Evaluation metric: RMSE
- Secondary metrics: MAE and R2

## 2. Dataset Split

- Original training rows: 9568
- Training split rows: 7654
- Validation rows: 1914
- Test rows: 2392
- Random state: 42

## 3. Baseline Model

- Model: Training Mean Predictor
- Training mean: 53.877
- Validation RMSE: 14.309
- Validation MAE: 11.287
- Validation R2: -0.0002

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

- Model: Ridge
- RMSE: 5.423
- MAE: 4.076
- R2: 0.8564

## 7. Baseline Improvement

RMSE improvement over baseline:
62.10 percent.

Required improvement: 30 percent.

30 percent criterion achieved:
YES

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
