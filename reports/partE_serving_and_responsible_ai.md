# Part E – Serving, MLOps and Responsible AI

## 1. Objective

Part E packages the Zomato Order Intelligence Platform for serving and documents its release controls, monitoring, drift detection, fairness evaluation, privacy safeguards and human oversight.

The API uses the saved ETA and cancellation-risk models and the support assistant components developed in earlier parts. The implementation is intended to provide consistent predictions and grounded support responses while preventing unsafe automated decisions.

## 2. API Implementation

The FastAPI application is implemented in `app/main.py`.

### Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Basic application response |
| GET | `/health` | Health check |
| GET | `/info` | Model and service information |
| POST | `/predict/eta` | Predict delivery time |
| POST | `/predict/cancel-risk` | Predict cancellation risk |
| POST | `/support/ask` | Retrieve and generate support answers |

Pydantic request validation is used to validate API inputs. Input and output guardrails are integrated into the application.

### API Verification

The API verification script is `tests/api_checks.py`.

| Verification | Result |
|---|---|
| GET `/` | PASSED |
| GET `/health` | PASSED |
| GET `/info` | PASSED |
| Invalid `items = 0` | HTTP 422 – PASSED |
| Invalid `weather = "storm"` | HTTP 422 – PASSED |
| Five ETA API/offline comparisons | PASSED |
| Five cancellation-risk API/offline comparisons | PASSED |
| Normal refund support question | HTTP 200 – PASSED |
| Prompt-injection attempt | Blocked – PASSED |

API predictions matched the saved offline pipelines on five untouched test rows within a tolerance of `1e-9`.

The support assistant retrieved the missing-items refund policy (`ZPOL-RF-01`) and blocked the tested prompt-injection attempt.

## 3. Packaging and Configuration

The project includes:

- `Dockerfile`
- `.dockerignore`
- `.gitignore`
- `requirements.txt`

The Dockerfile uses Python 3.12 slim, installs the dependencies from `requirements.txt`, copies the project and starts the FastAPI application using Uvicorn on port 8000.

The `.dockerignore` excludes the virtual environment, Git metadata, Python cache files, environment files and test cache.

The `.gitignore` excludes generated retrieval indexes, runtime prediction logs, Python cache files and environment files.

**Docker verification limitation:** Docker was not installed or used for this project verification. Therefore, a Docker image build and container runtime test have not been verified.

## 4. Release Gates

Release checks are implemented in `mlops/pipeline_gates.py`.

Three release gates are included:

1. Data quality gate
2. Model gate
3. Output gate

### Successful Release Verification

| Check | Result |
|---|---|
| Data quality gate | PASSED |
| Model gate | PASSED |
| Output gate | PASSED |

Verification details:

- Training rows: 9,568
- Test rows: 2,392
- Training cancellation share: 6.54%
- Minimum required cancellation share: 5%
- Cancellation threshold: 0.58
- ETA predictions checked: 100
- Cancellation predictions checked: 100

Final result: `ALL RELEASE GATES PASSED`.

### Controlled Failure Verification

A negative test temporarily changed the ETA model path to a nonexistent model file.

The data quality gate passed, but the model gate correctly blocked the release because the required model artifact was missing.

Expected exit code: `1`.

The test did not modify the actual model files.

This verifies that the release process can block deployment when a required artifact is unavailable.

## 5. Structured Logging and Monitoring

Structured prediction logging and monitoring are implemented in:

- `mlops/monitoring.py`
- Application integration in `app/main.py`

The API load test generated 200 requests.

### Load Test Results

| Metric | Result |
|---|---:|
| Total requests | 200 |
| Successful requests | 200 |
| Failed requests | 0 |
| Predictions recorded | 200 |
| Total errors | 0 |
| Cancellation flagged share (last 100) | 0.21 |

### Latency Results

| Metric | Latency |
|---|---:|
| P50 | 12.57 ms |
| P95 | 14.54 ms |
| P99 | 15.80 ms |

All 200 ETA and cancellation-risk API requests completed successfully.

Unknown categorical values generated scikit-learn warnings and were encoded as all zeros by the trained encoder.

Prediction logs are written to `logs/predictions.jsonl`.

The privacy design avoids logging raw request bodies and direct customer identifiers.

## 6. Data Drift Monitoring

Drift monitoring is implemented in `mlops/drift.py`.

The reference dataset is `data/train.csv`, and the baseline comparison dataset is `data/test.csv`.

A separate controlled shifted dataset, `data/test_shifted.csv`, was used to verify that the monitoring system detects intentional distribution changes.

### Methodology

- Numeric drift: Kolmogorov-Smirnov test and Population Stability Index (PSI).
- Categorical drift: PSI.
- PSI alert threshold: 0.20.
- KS significance level: 0.05.
- Numeric PSI uses 10 reference-based quantile bins.
- Missing numeric values are excluded from numeric calculations.
- Missing weather values are treated as a separate category.

A feature is flagged when its KS p-value is below 0.05 or its PSI is at least 0.20.

### Monitored Features

Numeric:
- `items`
- `order_value_inr`
- `distance_km`
- `prep_time_min`
- `rider_load`
- `promo_used`

Categorical:
- `weather`

`prep_time_min` and `rider_load` are monitored for operational data quality but are not used by the predictive models, following the leakage audit.

### Baseline Results

Reference dataset: 9,568 training rows.

Current dataset: 2,392 test rows.

All seven monitored features had PSI values below 0.10. No baseline drift alerts were triggered.

### Controlled Shifted-Data Experiment

Two intentional changes were introduced:

1. Every non-missing `distance_km` value was increased by 4 km.
2. Exactly 25% of the shifted dataset was assigned the `heavy_rain` category.

The shifted dataset contained 2,392 rows, including 598 heavy-rain rows.

| Feature | PSI | Drift |
|---|---:|---|
| distance_km | 4.893891 | Yes |
| weather | 0.245977 | Yes |

The distance KS p-value was approximately zero. Both intentionally shifted features triggered alerts.

### Drift Response Policy

1. Continue routine monitoring of all seven features.
2. Investigate features when the KS or PSI alert conditions are met.
3. Verify data quality and investigate the source of distribution changes.
4. Evaluate model performance using newly labelled production data.
5. Retrain only when sustained drift is accompanied by degraded model performance or a material change in the operating environment.
6. Validate any retrained model against the release gates before deployment.

A drift alert alone does not authorize automatic retraining or deployment.

Supporting artifacts:

- `mlops/drift.py`
- `mlops/run_drift_experiment.py`
- `reports/partE_drift_results.csv`
- `reports/partE_drift_experiment_results.csv`
- `reports/partE_drift_report.md`

## 7. Fairness Evaluation

Fairness evaluation was performed using the XGBoost cancellation-risk model on `data/test.csv`.

Evaluation configuration:

- Test orders: 2,392
- Decision threshold: 0.58
- Predicted cancellations: 440

### City-wise Results

| City | Orders | Actual cancellations | Predicted cancellations | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 97 | 0.1873 | 0.5758 | 0.1608 | 0.1959 |
| Delhi | 450 | 25 | 65 | 0.1444 | 0.6000 | 0.1176 | 0.2308 |
| Hyderabad | 426 | 29 | 75 | 0.1761 | 0.6552 | 0.1411 | 0.2533 |
| Mumbai | 525 | 29 | 118 | 0.2248 | 0.6897 | 0.1976 | 0.1695 |
| Pune | 473 | 41 | 85 | 0.1797 | 0.5122 | 0.1481 | 0.2471 |

### Group Fairness Metrics

| Metric | Value |
|---|---:|
| Demographic parity difference | 0.0803 |
| Equal opportunity difference | 0.1775 |
| Selection ratio | 0.6427 |

These metrics show differences in model outcomes across cities. They do not independently establish that the model is fair or unfair.

The number of actual cancellations ranges from 25 to 41 per city. Therefore, city-wise TPR and precision estimates may change noticeably with additional observations.

### Mitigation and Trade-offs

- Monitor selection rate, TPR, FPR and precision separately for each city.
- Investigate differences in data quality, restaurant mix, delivery distance, weather and order characteristics.
- Collect additional representative observations before making city-specific conclusions.
- Re-evaluate fairness metrics after retraining.
- Keep human review available for high-risk decisions.

A common threshold of 0.58 is retained across cities. City-specific thresholds could reduce some measured disparities but may create inconsistent decisions and change business costs.

Supporting files:

- `scripts/partE_fairness_evaluation.py`
- `reports/partE_fairness_by_city.csv`
- `reports/partE_fairness_summary.md`

## 8. Human Oversight and Decision Policy

The cancellation-risk model is intended to support operations teams. It must not independently trigger order rejection or cancellation.

The selected model is XGBoost, with a decision threshold of 0.58.

False-negative cost: INR 120.

False-positive cost: INR 15.

### Risk Bands

| Risk band | Probability | Orders | Operational action |
|---|---|---:|---|
| Low | Below 0.30 | 1,269 | Normal processing and routine monitoring |
| Medium | 0.30 to below 0.58 | 683 | Additional operational checks |
| High | 0.58 or above | 440 | Priority human review and proactive customer confirmation |

The 0.30 boundary is an operational review boundary, not an independently optimal threshold.

### Observed Test Results

| Risk band | Orders | Actual cancellations | Predicted cancellations | False positives | False negatives |
|---|---:|---:|---:|---:|---:|
| Low | 1,269 | 28 | 0 | 0 | 28 |
| Medium | 683 | 35 | 0 | 0 | 35 |
| High | 440 | 94 | 440 | 346 | 0 |
| Total | 2,392 | 157 | 440 | 346 | 63 |

The 346 false positives in the high-risk group must not be automatically cancelled.

### Business Cost

| Error type | Count | Cost per error | Total cost |
|---|---:|---:|---:|
| False positives | 346 | INR 15 | INR 5,190 |
| False negatives | 63 | INR 120 | INR 7,560 |
| Total | 409 | | INR 12,750 |

Business cost per 1,000 orders: INR 5,330.27.

High-risk orders represent approximately 184 orders per 1,000 that would enter the priority human-review workflow. These are observed test-set volumes, not guaranteed future operating rates.

Human operators retain authority to review and override model recommendations.

## 9. Privacy Classification and Data Protection

Privacy classification is documented in `reports/partE_privacy_classification.md`.

The classification covers the six generated CSV files and two JSON files.

The data categories include:

- Pseudonymous customer and transaction identifiers.
- Customer behavioural and location-related information.
- Transaction and payment-category information.
- Restaurant and business information.
- Operational information.
- Support-ticket free text and reference content.

Free-text fields may contain personal information and require additional content-level inspection.

### Privacy Controls

- Restrict access to customer and transaction identifiers.
- Treat linked pseudonymous records as personal data.
- Apply input and output guardrails to support text.
- Avoid storing unnecessary raw questions in prediction logs.
- Do not log raw request bodies, customer IDs, phone numbers or email addresses.
- Apply data minimisation and appropriate retention.
- Review privacy controls when new endpoints or logging fields are introduced.

Pseudonymisation is not the same as anonymisation. Artificial identifiers do not prove that a dataset is anonymous.

### Guardrail Verification

Input guard evaluation:

| Metric | Result |
|---|---:|
| True positives | 10 |
| False positives | 0 |
| False negatives | 0 |
| Precision | 1.00 |
| Recall | 1.00 |

Output guard evaluation:

| Test | Result |
|---|---|
| Email masking | PASS |
| Phone number masking | PASS |
| Card number masking | PASS |
| Multiple sensitive values masking | PASS |
| Approved Zomato link preservation | PASS |
| Unapproved link removal | PASS |

Total output tests: 8.

Passed: 8.

Failed: 0.

These tests verify the tested examples; they do not establish complete protection against every possible sensitive-data exposure.

## 10. Responsible AI Limitations

1. Model probabilities are estimates, not guarantees.
2. Cancellation predictions must not independently reject or cancel orders.
3. Human operators must retain decision-making authority.
4. Fairness metrics should be monitored over time and interpreted with sample sizes in mind.
5. Drift alerts require investigation and do not automatically authorize retraining.
6. Free-text data requires content-level privacy inspection.
7. The current project uses generated data. Real-customer deployment would require additional privacy, security, access-control and retention reviews.
8. Docker build and container runtime verification have not been completed.

## 11. Part E Artifact Summary

| Artifact | Purpose |
|---|---|
| `app/main.py` | FastAPI service |
| `app/rag_answer.py` | Support assistant answer generation |
| `app/retrieval.py` | Retrieval implementation |
| `tests/api_checks.py` | API verification |
| `mlops/pipeline_gates.py` | Release gates |
| `mlops/monitoring.py` | Structured monitoring |
| `mlops/drift.py` | Drift detection |
| `mlops/run_drift_experiment.py` | Controlled drift experiment |
| `scripts/partE_fairness_evaluation.py` | City-wise fairness evaluation |
| `reports/partE_drift_report.md` | Drift methodology and results |
| `reports/partE_fairness_summary.md` | Fairness metrics and interpretation |
| `reports/partE_human_oversight.md` | Risk bands and human decision policy |
| `reports/partE_privacy_classification.md` | Privacy classification and controls |
| `docs/model_card_eta.md` | ETA model documentation |
| `docs/model_card_cancel_risk.md` | Cancellation-risk model documentation |
| `docs/decisions.md` | Project decision log |
| `docs/verification_log.md` | Verification evidence |

## 12. Conclusion

The Part E implementation provides a FastAPI serving layer, input validation, release gates, structured monitoring, drift detection, fairness evaluation, privacy safeguards and a human-oversight policy.

The API checks, API/offline comparisons, 200-request load test, successful release-gate test and controlled release-failure test passed according to the recorded verification evidence.

The controlled drift experiment detected both intentional distribution changes. City-wise fairness differences were documented with mitigation strategies, and the cancellation-risk policy preserves human decision-making.

Docker build and runtime remain unverified and are explicitly recorded as limitations.
