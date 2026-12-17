# Part C – Customer Intelligence

## 1. Customer Segmentation

### 1.1 Features and Methodology

Customer segmentation was performed using the following behavioural features from `customers.csv`:

- `monthly_orders`
- `avg_order_value_inr`
- `promo_share`
- `late_night_share`

All four features were standardised before applying K-Means clustering.

K-Means was evaluated for K=2 to K=7 using `n_init=10` and `random_state=42`.

The Dunn Index was calculated as:

Dunn Index = Minimum inter-cluster distance / Maximum intra-cluster distance.

A higher Dunn Index indicates better cluster separation relative to cluster spread.

### 1.2 K-Means Evaluation

| K | WCSS | Dunn Index |
|---|---:|---:|
| 2 | 3587.042519 | 0.174048 |
| 3 | 900.642647 | 0.334182 |
| 4 | 811.790502 | 0.010842 |
| 5 | 741.751326 | 0.013770 |
| 6 | 702.148664 | 0.028165 |
| 7 | 667.213076 | 0.028165 |

**Selected K = 3.**

K=3 has the highest Dunn Index, indicating the best separation relative to cluster spread among the tested values. WCSS also drops substantially from K=2 to K=3, after which reductions become smaller.

### 1.3 Customer Segment Profiles

The following table reports cluster means in the original, unscaled feature units.

| Segment | Customer Count | Monthly Orders | Average Order Value (INR) | Promo Share | Late-night Share |
|---|---:|---:|---:|---:|---:|
| 0 | 338 | 5.076 | 647.268 | 0.150 | 0.402 |
| 1 | 842 | 3.063 | 280.618 | 0.101 | 0.054 |
| 2 | 620 | 9.008 | 421.314 | 0.451 | 0.097 |

### 1.4 Segment Names and Business Actions

**Segment 0 – Premium Night Owls**

These customers have a high average order value and relatively high late-night activity.

Action: Promote premium late-night meals and relevant restaurant recommendations.

**Segment 1 – Budget Casual Customers**

These customers have fewer monthly orders and a lower average order value.

Action: Offer affordable combos and value-based promotions.

**Segment 2 – Frequent Deal Seekers**

These customers have the highest monthly order frequency and promo share.

Action: Provide loyalty rewards and personalised promotional offers.

---

## 2. Principal Component Analysis (PCA)

PCA was applied to the four standardised customer behavioural features.

### 2.1 Explained Variance Ratio

| Principal Component | Explained Variance Ratio |
|---|---:|
| PC1 | 0.53410529 |
| PC2 | 0.40457350 |
| PC3 | 0.03369914 |
| PC4 | 0.02762207 |

**Number of components required to explain at least 95% variance: 3.**

### 2.2 PCA Coordinates of Cluster Centroids

| Segment | PC1 | PC2 |
|---|---:|---:|
| 0 | 1.433960 | 2.230463 |
| 1 | -1.510579 | 0.039807 |
| 2 | 1.269723 | -1.270023 |

### 2.3 PCA Limitations

PCA is a linear dimensionality-reduction technique, so nonlinear relationships between customer behaviours may not be fully represented. The first two components explain approximately 93.87% of the variance, so the 2D projection does not retain all information from the original four features.

---

## 3. Anomaly Detection – Method Comparison

Anomaly detection was performed on the combined cleaned training and testing orders using `anomaly_truth.csv` as the reference labels.

The Z-score and IQR methods were applied to `order_value_inr`. The Z-score method flags observations with an absolute z-score greater than 3. Isolation Forest was evaluated using the following five features:

- `items`
- `order_value_inr`
- `distance_km`
- `prep_time_min`
- `rider_load`

Numeric missing values were median-imputed.

### 3.1 Anomaly Detection Results

| Method | Flagged Orders | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-score (|z| > 3) | 120 | 120 | 1.000 | 1.000 | 1.000 |
| IQR | 156 | 120 | 0.769 | 1.000 | 0.870 |
| Isolation Forest (0.01) | 120 | 117 | 0.975 | 0.975 | 0.975 |

### 3.2 Isolation Forest Contamination Sensitivity

| Contamination | Flagged Orders | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.000 | 0.500 | 0.667 |
| 0.010 | 120 | 117 | 0.975 | 0.975 | 0.975 |
| 0.020 | 240 | 120 | 0.500 | 1.000 | 0.667 |

### 3.3 Deployment Recommendation

The Z-score method achieved the best results, with 120 flagged orders, 120 true positives, 1.00 precision, 1.00 recall and 1.00 F1. Therefore, it is the preferred method on this labelled dataset. However, order value has strong positive skewness (10.4566), which makes the Z-score method potentially sensitive to distribution changes and masking by extreme values. Although strong skew is present, masking is not evident in the current evaluation because all known anomalies were detected. The Isolation Forest at 0.01 contamination is a strong alternative, achieving 0.975 F1.

---

## 4. Item-Based Collaborative Filtering

An item-based collaborative filtering recommender was developed using the user-restaurant interaction ratings from `interactions.csv`.

### 4.1 Interaction Matrix and Sparsity

| Metric | Value |
|---|---:|
| Total Users | 2,996 |
| Total Restaurants | 80 |
| Possible User-Restaurant Ratings | 239,680 |
| Observed Ratings | 19,694 |
| Matrix Sparsity | 91.7832% |

The high sparsity indicates that most users have rated only a small fraction of available restaurants.

### 4.2 Train-Test Evaluation

Interactions were randomly split into 80% training and 20% testing data using `random_state=42`.

| Evaluation Metric | Global Mean Baseline | Item-Based Collaborative Filtering |
|---|---:|---:|
| RMSE | 1.1751 | 1.0055 |
| MAE | Not calculated | 0.7174 |

The item-based collaborative filtering model achieved a lower RMSE than the global-mean baseline, indicating improved rating prediction on the test set.

### 4.3 Recommendation Methodology

The recommender uses mean-centred user ratings and cosine similarity between restaurant rating vectors.

For each user and target restaurant:

1. Only restaurants rated by the user in the training data are considered as neighbours.
2. Only positive similarities are retained.
3. At most the 10 highest-similarity neighbours are selected. Ties are resolved by smaller `restaurant_id`.
4. The predicted rating is calculated using the user's mean rating and similarity-weighted mean-centred neighbour ratings.
5. If no positive neighbours are available, the user's mean rating is used.
6. If the user has no training ratings, the global training mean is used.

For final recommendations, the model is refitted using all available interactions. Restaurants already rated by a user are excluded from that user's recommendations.


### 4.4 Top-5 Restaurant Recommendations

Recommendations are sorted by predicted rating in descending order. Restaurants already rated by each user are excluded.

**User 1**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

**User 2**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680031 |
| 5 | 59 | 4.644614 |

**User 3**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |

The recommendation results match the supplied reference restaurant IDs. The complete output is saved in `reports/partC_recommendations.csv`.

---

## 5. Part C Output Files

The following output files were generated:

| File | Description |

|---|---|
| `reports/partC_kmeans_results.csv` | K-Means WCSS and Dunn Index results |
| `reports/partC_segment_profiles.csv` | Customer cluster profiles |
| `reports/partC_pca_centroids.csv` | PCA centroid coordinates |
| `reports/partC_anomaly_results.csv` | Anomaly detection method comparison |
| `reports/partC_anomaly_sensitivity.csv` | Isolation Forest contamination sensitivity |
| `reports/partC_recommendations.csv` | Top-5 restaurant recommendations |
| `data/customers_segmented.csv` | Customer data with assigned segment labels |

**Conclusion:** Part C applies customer segmentation, PCA, anomaly detection and item-based collaborative filtering to derive customer intelligence, identify unusual orders and generate personalised restaurant recommendations.
