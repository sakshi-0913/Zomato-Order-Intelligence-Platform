# Part A - Exploratory Data Analysis

Training records analysed: 9568

## 1. Skewness Analysis

| Feature | Skewness Before | Skewness After Log1p |
|---|---:|---:|
| delivery_time_min | 0.717260 | -0.073006 |
| order_value_inr | 10.577801 | 0.674052 |

## 2. Top 3 Features Correlated with Delivery Time

| Feature | Correlation |
|---|---:|
| distance_km | 0.782005 |
| prep_time_min | 0.370282 |
| rider_load | 0.191450 |

## 3. Data Quality Audit

| Dimension | Defect | Affected Records | Cleaning Step |
|---|---|---:|---|
| Accuracy | Impossible item counts and negative distances | 40 | Step 4 - Remove impossible records |
| Completeness | Records with at least one missing audited value | 1382 | Step 2 - Standardize strings |
| Consistency | Inconsistent city names, invalid order values, or invalid timestamp formats | 1000 | Step 2 and Step 3 |
| Timeliness | Timestamps outside the required date window | 0 | Step 3 - Convert data types and validate dates |

## 4. Completeness Details

- Records with missing audited values: 1382
- Total missing cells in audited columns: 1440

## 5. EDA Interpretation

- Log1p transformation was applied to delivery_time_min and order_value_inr.
- Correlation values indicate the strength and direction of the linear relationship with delivery time.
- Correlation does not establish causation.
- EDA calculations were performed using the imputed training dataset only.
