# Part B - Tree Ensemble Evaluation

## Validation protocol

The original training dataset was divided into 80% training
and 20% validation using random_state=42.

Restaurant frequency counts were calculated using only
the training portion. The preprocessing pipeline was fitted
on the training portion and applied to validation data.

The held-out test dataset was not used in this experiment.

## Random Forest

- OOB R2: 0.8352
- Validation R2: 0.8360
- Validation RMSE: 5.7951 minutes

### Top 5 impurity-based feature importances

| feature                            |   importance |
|:-----------------------------------|-------------:|
| numeric__distance_km               |    0.640268  |
| numeric__avg_prep_min              |    0.127808  |
| numeric__distance_rain_interaction |    0.0559461 |
| numeric__rider_load                |    0.0318352 |
| numeric__peak_hour                 |    0.0224325 |

### Top 5 permutation feature importances

| feature                            |   importance_mean |   importance_std |
|:-----------------------------------|------------------:|-----------------:|
| numeric__distance_km               |          9.9106   |        0.102943  |
| numeric__avg_prep_min              |          2.85704  |        0.0537377 |
| numeric__distance_rain_interaction |          1.4139   |        0.041136  |
| numeric__rider_load                |          0.734233 |        0.0627777 |
| numeric__peak_hour                 |          0.704935 |        0.0735288 |

## XGBoost

- Best iteration: 182
- Validation RMSE: 5.5114 minutes
- Validation R2: 0.8516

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
