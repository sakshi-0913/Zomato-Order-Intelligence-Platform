
# Model Card: Delivery Time (ETA) Prediction

## 1. Model Overview
- **Project:** Zomato Order Intelligence Platform
- **Model Name:** ETA Prediction Model
- **Task:** Regression
- **Objective:** Predict estimated food delivery time in minutes for an order.
- **Algorithm:** ElasticNet Regression
- **Model File:** `models/eta_pipeline.joblib`

## 2. Intended Use
The model is designed to estimate food delivery time using order-related information. Its predictions can help customers understand expected delivery time and support delivery operations.

## 3. Training Configuration
- **Algorithm:** ElasticNet
- **Alpha:** 0.001
- **L1 Ratio:** 0.8
- **Cross-Validation:** 5-fold
- **Target Variable:** Delivery time in minutes

## 4. Evaluation Results

Performance on the untouched test dataset:

| Metric | Result |
|---|---:|
| RMSE | 5.5866 minutes |
| MAE | 4.1552 minutes |
| RÂ² Score | 0.8565 |

The model explains approximately 85.65% of the variance in delivery time on the test dataset.

## 5. Performance Interpretation
- The MAE indicates an average absolute prediction error of approximately 4.16 minutes.
- The RMSE is approximately 5.59 minutes, penalising larger prediction errors more strongly.
- The RÂ² score of 0.8565 indicates good predictive performance on the test dataset.

## 6. Limitations and Risks
- Actual delivery time may vary due to unexpected traffic, weather, restaurant delays and rider availability.
- Predictions depend on the quality and availability of input features.
- Model performance may decrease when real-world data differs significantly from training data.
- Predictions should be treated as estimates, not guaranteed delivery times.

## 7. Responsible AI Considerations
- Avoid presenting predicted delivery times as guaranteed values.
- Monitor prediction errors across different cities.
- Monitor input data quality and feature drift.
- Do not use ETA predictions as the sole basis for decisions affecting delivery partners.

## 8. Model Artifact
- **Saved Location:** `models/eta_pipeline.joblib`
- **Model Type:** Scikit-learn Pipeline
- **Evaluation:** Held-out test dataset

## 9. Conclusion
The ElasticNet ETA model achieved a test RMSE of 5.5866 minutes, MAE of 4.1552 minutes and RÂ² score of 0.8565. It provides a useful baseline for estimating food delivery time, subject to continuous monitoring and periodic evaluation.
