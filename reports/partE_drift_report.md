# Part E – Data Drift Monitoring Report

## 1. Objective

Monitor changes between the training reference dataset and the current test dataset to identify potential data drift. A controlled shifted-data experiment was also performed to verify that the monitoring system detects intentional distribution changes.

## 2. Methodology

- Reference dataset: `data/train.csv`
- Current dataset: `data/test.csv`
- Shifted dataset: `data/test_shifted.csv`
- Numeric drift: Kolmogorov-Smirnov (KS) test and Population Stability Index (PSI).
- Categorical drift: PSI.
- PSI alert threshold: 0.20.
- KS significance level: 0.05.
- Numeric PSI uses 10 reference-based quantile bins.
- Infinite outer bin boundaries ensure shifted extreme values are included.
- Missing numeric values are excluded from numeric calculations.
- Missing weather values are treated as a separate category.

A feature is flagged when its KS p-value is below 0.05 or its PSI is at least 0.20.

## 3. Features Monitored

Six numeric features:

- `items`
- `order_value_inr`
- `distance_km`
- `prep_time_min`
- `rider_load`
- `promo_used`

One categorical feature:

- `weather`

`prep_time_min` is monitored for operational data quality but is excluded from the predictive models because it is not reliably available at order time. `rider_load` is monitored and retained as a predictive feature because the current assigned rider load is treated as observable at order time, consistently with the leakage audit.

## 4. Baseline Drift Results

Reference: 9,568 training rows.

Current: 2,392 test rows.

| Feature | KS p-value | PSI | Drift |
|---|---:|---:|---|
| items | 0.999620 | 0.000744 | No |
| order_value_inr | 0.886114 | 0.001676 | No |
| distance_km | 0.847073 | 0.003085 | No |
| prep_time_min | 0.832382 | 0.002971 | No |
| rider_load | 1.000000 | 0.000899 | No |
| promo_used | 0.999620 | 0.000308 | No |
| weather | N/A | 0.000682 | No |

No baseline drift alerts were triggered.

### 4.1 Baseline Weather Category Counts

| Category | Training | Test |
|---|---:|---:|
| Missing | 193 | 46 |
| clear | 6,566 | 1,670 |
| heavy_rain | 756 | 184 |
| rain | 2,053 | 492 |

### 4.2 Baseline Distance PSI Bin Counts

| Bin | Lower bound | Upper bound | Training count | Test count |
|---|---:|---:|---:|---:|
| 1 | -Infinity | 1.23 | 915 | 251 |
| 2 | 1.23 | 1.84 | 917 | 208 |
| 3 | 1.84 | 2.40 | 918 | 240 |
| 4 | 2.40 | 2.97 | 917 | 234 |
| 5 | 2.97 | 3.56 | 914 | 231 |
| 6 | 3.56 | 4.27 | 919 | 234 |
| 7 | 4.27 | 5.11 | 920 | 237 |
| 8 | 5.11 | 6.182 | 924 | 214 |
| 9 | 6.182 | 7.89 | 917 | 217 |
| 10 | 7.89 | Infinity | 919 | 235 |

## 5. Controlled Shifted-Data Experiment

A separate shifted dataset was generated without modifying the original test dataset.

Two intentional changes were introduced:

1. Every non-missing `distance_km` value was increased by 4 km.
2. Exactly 25% of the dataset was assigned the `heavy_rain` category.

Dataset details:

- Total rows: 2,392
- Heavy-rain rows: 598
- Heavy-rain share: 25.00%
- Random seed: 42

### 5.1 Shifted Experiment Results

| Feature | KS p-value | PSI | Drift |
|---|---:|---:|---|
| items | 0.999620 | 0.000744 | No |
| order_value_inr | 0.886114 | 0.001676 | No |
| distance_km | Approximately 0 | 4.893891 | Yes |
| prep_time_min | 0.832382 | 0.002971 | No |
| rider_load | 1.000000 | 0.000899 | No |
| promo_used | 0.999620 | 0.000308 | No |
| weather | N/A | 0.245977 | Yes |

Both intentionally shifted features triggered drift alerts.

### 5.2 Shifted Distance PSI Bin Counts

| Bin | Training count | Shifted test count |
|---|---:|---:|
| 1 | 915 | 0 |
| 2 | 917 | 0 |
| 3 | 918 | 0 |
| 4 | 917 | 0 |
| 5 | 914 | 0 |
| 6 | 919 | 0 |
| 7 | 920 | 207 |
| 8 | 924 | 405 |
| 9 | 917 | 656 |
| 10 | 919 | 1,033 |

The shifted observations moved toward higher distance bins, producing a PSI of 4.893891.

### 5.3 Shifted Weather Category Counts

| Category | Training count | Shifted test count |
|---|---:|---:|
| Missing | 193 | 33 |
| clear | 6,566 | 1,242 |
| heavy_rain | 756 | 598 |
| rain | 2,053 | 519 |

The heavy-rain category increased to exactly 25% of the shifted test dataset.

Weather PSI increased to 0.245977, exceeding the alert threshold.

## 6. PSI Interpretation

The following interpretation is used:

- PSI below 0.10: Little or no significant distribution change.
- PSI from 0.10 to below 0.20: Moderate change; monitor closely.
- PSI of 0.20 or higher: Significant distribution change; trigger an alert.

The baseline PSI values were all below 0.10.

The shifted distance and weather features exceeded 0.20, confirming that the monitoring system detects the introduced distribution changes.

## 7. Retraining and Monitoring Rule

The following operational policy is recommended:

1. Continue routine monitoring of all seven features.
2. Trigger a drift alert when numeric KS p-value is below 0.05 or PSI reaches 0.20.
3. Trigger a categorical weather drift alert when PSI reaches 0.20.
4. Investigate the source of the distribution change and verify data quality.
5. Evaluate model performance on newly labelled production data.
6. Retrain only when sustained drift is accompanied by degraded model performance or a material change in the operating environment.
7. Validate the retrained model against the existing release gates before deployment.

A drift alert alone does not automatically authorize model retraining or deployment.

## 8. Conclusion

The baseline comparison between training and test datasets showed no significant drift alerts.

The controlled shifted-data experiment successfully detected both intentional changes:

- Distance increased by 4 km: PSI 4.893891 and KS p-value approximately zero.
- Heavy-rain share increased to 25%: weather PSI 0.245977.

The results demonstrate that the implemented drift monitoring system can identify both numeric and categorical distribution changes.

## 9. Generated Artifacts

- `mlops/drift.py`
- `mlops/run_drift_experiment.py`
- `data/test_shifted.csv`
- `reports/partE_drift_results.csv`
- `reports/partE_drift_experiment_results.csv`
- `reports/partE_drift_report.md`