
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
- Training mean: 53.9166
- Test RMSE: 14.7496
- Evaluation: Baseline predicts the training-set mean for every test order.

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
7. XGBoost

## 6. Best Validation Model

- Model: Ridge
- RMSE: 5.423
- MAE: 4.076
- R2: 0.8564

## 7. Baseline Improvement

- Baseline test RMSE: 14.7496 minutes
- Final model test RMSE: 5.5866 minutes
- RMSE improvement over baseline: 62.12 percent.
- Required improvement: At least 30 percent.
- 30 percent criterion achieved: YES

The final model exceeds the required 30 percent test RMSE improvement target. The baseline and final model test metrics are reporting figures from the held-out test dataset.

## 8. Data Leakage Prevention

- Test data was not used for model selection.
- Restaurant frequency was calculated from training data.
- Validation data was used for model comparison.
- Test data is reserved for final evaluation.

## 9. Completed Work

- Five-fold cross-validation
- Hyperparameter tuning
- KNN evaluation for k = 3 to 31
- Ridge, Lasso, and ElasticNet regularization comparison
- Random Forest OOB and validation evaluation
- XGBoost early stopping evaluation
- Randomized search with 20 configurations
- Residual and segment analysis
- Final test evaluation
- Model serialization and artifact verification
- Linear design matrix full-rank verification

## Linear Model Coefficients — Task 3

The top three coefficients from the fitted Linear Regression model are:

| Feature | Coefficient | Interpretation |
|---|---:|---|
| weather_heavy_rain | +14.2722 | Heavy rain is associated with an estimated 14.27-minute increase compared with the baseline weather category, clear. |
| distance_km | +11.0758 | A one-standard-deviation increase in delivery distance is associated with an estimated 11.08-minute increase. |
| weather_rain | +6.1432 | Rain is associated with an estimated 6.14-minute increase compared with the baseline weather category, clear. |

Numeric features are standardized, so the distance coefficient represents a one-standard-deviation increase, not one kilometre. Categorical weather coefficients are interpreted relative to the reference category, clear.

## Regularisation Comparison — Task 4

The expanded five-fold cross-validation search used eight logarithmically spaced alpha values for each regularisation family.

| Model | Best alpha | Best l1_ratio | Mean CV RMSE |
|---|---:|---:|---:|
| Ridge | 1.9307 | — | 5.41775 |
| Lasso | 0.0139 | — | 5.41321 |
| ElasticNet | 0.0027 | 0.8 | 5.41655 |

The best Lasso model set exactly 13 coefficients to zero:

- numeric__items
- numeric__rating
- numeric__hour
- numeric__hour_sin
- numeric__restaurant_frequency
- categorical__city_Delhi
- categorical__city_Mumbai
- categorical__city_Pune
- categorical__payment_mode_cod
- categorical__payment_mode_wallet
- categorical__cuisine_North Indian
- categorical__cuisine_Pizza
- categorical__distance_band_medium

Lasso uses L1 regularisation, which can shrink coefficients exactly to zero and perform feature selection. Ridge uses L2 regularisation, which shrinks coefficients toward zero but generally does not make them exactly zero.

The expanded search results are saved in `reports/eta_regularization_grid_results.csv`, and the zero-coefficient list is saved in `reports/eta_lasso_zero_coefficients.csv`.