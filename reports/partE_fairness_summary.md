# Part E – Fairness Evaluation

## Evaluation Configuration

- Model: XGBoost
- Dataset: data/test.csv
- Test orders: 2392
- Decision threshold: 0.58
- Predicted cancellations: 440

## City-wise Fairness Metrics

| city | total_orders | actual_cancelled | predicted_cancelled | true_positive | false_positive | true_negative | false_negative | selection_rate | TPR | FPR | precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 97 | 19 | 78 | 407 | 14 | 0.1873 | 0.5758 | 0.1608 | 0.1959 |
| Delhi | 450 | 25 | 65 | 15 | 50 | 375 | 10 | 0.1444 | 0.6000 | 0.1176 | 0.2308 |
| Hyderabad | 426 | 29 | 75 | 19 | 56 | 341 | 10 | 0.1761 | 0.6552 | 0.1411 | 0.2533 |
| Mumbai | 525 | 29 | 118 | 20 | 98 | 398 | 9 | 0.2248 | 0.6897 | 0.1976 | 0.1695 |
| Pune | 473 | 41 | 85 | 21 | 64 | 368 | 20 | 0.1797 | 0.5122 | 0.1481 | 0.2471 |


## Group Fairness Metrics

| Metric | Value |
|---|---:|
| Demographic parity difference | 0.0803 |
| Equal opportunity difference | 0.1775 |
| Selection ratio | 0.6427 |

## Metric Definitions

- Selection rate: Predicted cancellations divided by total orders.
- TPR: Correctly predicted cancellations divided by actual cancellations.
- FPR: Incorrectly predicted cancellations divided by actual non-cancellations.
- Precision: Correctly predicted cancellations divided by all predicted cancellations.
- Demographic parity difference: Maximum minus minimum city selection rate.
- Equal opportunity difference: Maximum minus minimum city TPR.
- Selection ratio: Minimum city selection rate divided by maximum city selection rate.

## Interpretation

These metrics describe differences in model outcomes across cities.
They do not by themselves establish that the model is fair or unfair.
Small differences in actual cancellation counts should be considered
when interpreting city-wise TPR and precision.


## Fairness Interpretation, Mitigation and Trade-offs

### Observations

The evaluation shows differences in cancellation-risk predictions across the five cities.

Mumbai has the highest selection rate (22.48%) and false positive rate (19.76%), while Delhi has the lowest selection rate (14.44%) and false positive rate (11.76%).

The equal opportunity difference is 0.1775, indicating a difference in true positive rates between cities.

These results indicate outcome disparities that require monitoring. They do not independently establish that the model is discriminatory.

### Small-Sample Considerations

The number of actual cancelled orders ranges from 25 to 41 per city. Therefore, city-wise TPR and precision estimates may change noticeably with a small number of additional observations.

These metrics should be monitored over time rather than treated as definitive evidence from one test sample.

### Mitigation Strategy

1. Monitor selection rate, TPR, FPR and precision separately for each city.
2. Investigate differences in data quality, restaurant mix, delivery distance, weather and order characteristics.
3. Collect additional representative observations before making city-specific conclusions.
4. Re-evaluate fairness metrics after model retraining.
5. Keep human review available for high-risk cancellation decisions.
6. Do not automatically reject or cancel customer orders solely because of a model prediction.

### Trade-offs

The current model uses one common threshold of 0.58 across all cities. This provides a consistent decision rule.

Changing thresholds independently for each city could reduce some measured disparities, but it could also create inconsistent decisions and change false-positive and false-negative costs.

Therefore, the current common threshold is retained while city-level outcomes are monitored. Any future mitigation should be evaluated against both fairness metrics and business costs.
