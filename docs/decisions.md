
# Technical Decisions â€“ Zomato Order Intelligence Platform

## 1. Data Foundation
- Used the official project data generator without modifying it.
- Removed duplicate and invalid records during data cleaning.
- Applied consistent preprocessing to maintain data quality.
- Kept audit reports to document cleaning decisions.

## 2. ETA Prediction
- Selected ElasticNet regression after model evaluation and cross-validation.
- Used a preprocessing and modelling pipeline.
- Final test RMSE: 5.5866 minutes.
- Final test MAE: 4.1552 minutes.
- Final test RÂ²: 0.8565.
- Saved the final model as `models/eta_pipeline.joblib`.

## 3. Cancellation Risk Prediction
- Selected XGBoost based on cross-validated PR-AUC.
- Used cancellation as the positive class.
- Addressed class imbalance during model training and evaluation.
- Saved the final cancellation pipeline as `models/cancel_pipeline.joblib`.
- Stored the selected decision threshold in `models/cancel_threshold.json`.

## 4. Customer Segmentation
- Evaluated K values from 2 to 7.
- Selected the final segmentation based on clustering metrics and interpretability.
- Used PCA for dimensionality reduction and visualization.
- Created segment profiles and business recommendations.

## 5. Support Assistant
- Used Dense, BM25, Hybrid RRF and Cross-Encoder retrieval strategies.
- Selected Cross-Encoder reranking based on retrieval evaluation.
- Used a similarity threshold to control unsupported answers.
- Kept answers grounded in the help-center knowledge base.
- Used a deterministic stub for answer generation and evaluation where applicable.

## 6. Guardrails and Responsible AI
- Implemented input validation and prompt-injection checks.
- Masked sensitive information in assistant responses.
- Removed non-allowlisted links.
- Documented privacy, fairness, safety and model limitations.
- Kept model predictions as decision-support signals, not guaranteed outcomes.

## 7. Serving and Monitoring
- Used FastAPI to expose prediction and support endpoints.
- Added data-quality, model and output release gates.
- Implemented structured prediction logging and latency monitoring.
- Added statistical drift checks using KS tests and PSI.
- Documented model risks and responsible AI considerations.

## 8. General Decision
The project prioritizes reproducibility, measurable evaluation, data quality, explainability and responsible deployment. Model performance should be monitored after deployment, and predictions should supportâ€”not replaceâ€”human decisions.
