# Part E – Fairness Evaluation

## Evaluation Configuration

- Model: XGBoost
- Dataset: data/test.csv
- Test orders: 2392
- Decision threshold: 0.1
- Predicted cancellations: 433

## City-wise Fairness Metrics

| city | total_orders | actual_cancelled | predicted_cancelled | true_positive | false_positive | true_negative | false_negative | selection_rate | TPR | FPR | precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 97 | 19 | 78 | 407 | 14 | 0.1873 | 0.5758 | 0.1608 | 0.1959 |
| Delhi | 450 | 25 | 68 | 14 | 54 | 371 | 11 | 0.1511 | 0.5600 | 0.1271 | 0.2059 |
| Hyderabad | 426 | 29 | 75 | 20 | 55 | 342 | 9 | 0.1761 | 0.6897 | 0.1385 | 0.2667 |
| Mumbai | 525 | 29 | 114 | 19 | 95 | 401 | 10 | 0.2171 | 0.6552 | 0.1915 | 0.1667 |
| Pune | 473 | 41 | 79 | 23 | 56 | 376 | 18 | 0.1670 | 0.5610 | 0.1296 | 0.2911 |


## Group Fairness Metrics

| Metric | Value |
|---|---:|
| Demographic parity difference | 0.0660 |
| Equal opportunity difference | 0.1297 |
| Selection ratio | 0.6959 |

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
