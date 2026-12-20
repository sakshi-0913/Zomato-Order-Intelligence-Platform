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
- Cancellation threshold: 0.65
- ETA predictions checked: 100
- Cancellation predictions checked: 100

Final result: `ALL RELEASE GATES PASSED`.

### Controlled Failure Verification

A deliberate negative test temporarily modified a copy of the training dataset so that all values of the `items` feature were constant.

The data quality gate correctly detected the constant feature and blocked the release.

Observed error: `ETA: Constant features found: [0]`.

Expected exit code: `1`.

The original training dataset and model artifacts were preserved. The temporary corrupted dataset was cleaned up after the test.

This verifies that the release process can detect invalid input data and block deployment.

## 5. Structured Logging and Monitoring

Structured prediction logging and monitoring are implemented in:

- `mlops/monitoring.py`
- Application integration in `app/main.py`

The API load test generated 200 requests using the ETA and cancellation-risk endpoints.

### Load Test Results

| Metric | Result |
|---|---:|
| Total requests | 200 |
| Successful requests | 200 |
| Failed requests | 0 |
| Predictions recorded | 200 |
| Total errors | 0 |
| Cancellation flagged share (last 100) | 0.40 |

### Endpoint Latency Results

| Endpoint | P50 | P95 | P99 |
|---|---:|---:|---:|
| ETA | 19.96 ms | 28.43 ms | 30.94 ms |
| Cancellation risk | 21.15 ms | 28.91 ms | 31.36 ms |

### Aggregate Internal Monitoring Latency

| Metric | Latency |
|---|---:|
| P50 | 17.17 ms |
| P95 | 24.48 ms |
| P99 | 26.94 ms |

All 200 ETA and cancellation-risk API requests completed successfully.

Endpoint latency measurements include client-side request overhead, while aggregate internal monitoring latency measures prediction processing recorded by the application.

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

`prep_time_min` is monitored for operational data quality but is excluded from the predictive models because it is not reliably available at order time. `rider_load` is monitored and retained as a predictive feature because the current assigned rider load is treated as observable at order time, consistently with the leakage audit.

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

### Evaluation Configuration

- Test orders: 2,392
- Decision threshold: 0.65
- Predicted cancellations: 311

### City-wise Results

| City | Orders | Actual cancellations | Predicted cancellations | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 68 | 0.131274 | 0.393939 | 0.113402 | 0.191176 |
| Delhi | 450 | 25 | 44 | 0.097778 | 0.560000 | 0.070588 | 0.318182 |
| Hyderabad | 426 | 29 | 54 | 0.126761 | 0.517241 | 0.098237 | 0.277778 |
| Mumbai | 525 | 29 | 81 | 0.154286 | 0.655172 | 0.125000 | 0.234568 |
| Pune | 473 | 41 | 64 | 0.135307 | 0.414634 | 0.108796 | 0.265625 |

### Group Fairness Metrics

| Metric | Value |
|---|---:|
| Demographic parity difference | 0.0565 |
| Equal opportunity difference | 0.2612 |
| Selection ratio | 0.6337 |

These metrics show differences in model outcomes across cities. They do not independently establish that the model is fair or unfair.

The number of actual cancellations ranges from 25 to 41 per city. Therefore, city-wise TPR and precision estimates may change noticeably with additional observations.

### Mitigation and Trade-offs

- Monitor selection rate, TPR, FPR and precision separately for each city.
- Investigate differences in data quality, restaurant mix, delivery distance, weather and order characteristics.
- Collect additional representative observations before making city-specific conclusions.
- Re-evaluate fairness metrics after retraining.
- Keep human review available for high-risk decisions.

A common threshold of 0.65 is retained across cities. City-specific thresholds could reduce some measured disparities but may create inconsistent decisions and change business costs.

### Supporting Files

- `scripts/partE_fairness_evaluation.py`
- `reports/partE_fairness_by_city.csv`
- `reports/partE_fairness_summary.md`

## 8. Human Oversight and Decision Policy

The cancellation-risk model is intended to support operations teams. It must not independently trigger order rejection or cancellation.

The selected model is XGBoost, with a decision threshold of 0.65.

False-negative cost: INR 120.

False-positive cost: INR 15.

### Risk Bands

| Risk band | Probability | Orders | Operational action |
|---|---|---:|---|
| Low | Below 0.30 | 1,275 | Normal processing and routine monitoring |
| Medium | 0.30 to below 0.65 | 806 | Additional operational checks; verify delivery and restaurant conditions |
| High | 0.65 or above | 311 | Priority human review and proactive customer confirmation |

The 0.30 boundary is an operational review boundary. The 0.65 boundary is the selected business-cost threshold determined using training out-of-fold probabilities in Part B.

### Observed Test Results

| Risk band | Orders | Actual cancellations | Predicted cancellations | False positives | False negatives |
|---|---:|---:|---:|---:|---:|
| Low | 1,275 | 27 | 0 | 0 | 27 |
| Medium | 806 | 52 | 0 | 0 | 52 |
| High | 311 | 78 | 311 | 233 | 0 |
| Total | 2,392 | 157 | 311 | 233 | 79 |

The high-risk group contains all 311 orders whose predicted cancellation probability meets or exceeds 0.65.

The model identifies 78 actual cancellations in this group. The other 233 orders are false positives and should not be automatically cancelled.

### Human Actions

**Low Risk**
- Continue normal order processing.
- Do not interrupt customers based only on a low model score.
- Continue standard operational monitoring.

**Medium Risk**
- Check restaurant preparation and rider availability.
- Review unusual delivery distance or operational conditions.
- Perform additional checks without automatically cancelling the order.

**High Risk**
- Send the order for priority human review.
- Proactively confirm the order with the customer when appropriate.
- Check restaurant and rider conditions.
- Allow the human operator to decide the next action.
- Do not automatically reject or cancel an order based only on the prediction.

### Business Cost Analysis

| Error type | Count | Cost per error | Total cost |
|---|---:|---:|---:|
| False positives | 233 | INR 15 | INR 3,495 |
| False negatives | 79 | INR 120 | INR 9,480 |
| Total | 312 | | INR 12,975 |

Total test orders: 2,392.

Business cost per 1,000 orders:

INR 12,975 / 2,392 × 1,000 = INR 5,424.33.

These results match the Part B selected-threshold test result.

### Orders per 1,000

| Risk band | Orders | Share of orders | Orders per 1,000 |
|---|---:|---:|---:|
| Low | 1,275 | 53.30% | 532.69 |
| Medium | 806 | 33.70% | 336.96 |
| High | 311 | 13.00% | 130.35 |
| Total | 2,392 | 100% | 1,000 |

These are observed test-set volumes, not guaranteed future operating rates.

### Limitations

1. Model probabilities are estimates, not guarantees that an order will be cancelled.
2. False positives must not result in automatic order rejection.
3. Human operators should have authority to override model recommendations.
4. Risk bands should be monitored as operational volumes and data distributions change.
5. Threshold changes should be evaluated against fairness metrics and business costs.
6. Human-review capacity should be considered before deployment.

The policy documents human decision-making requirements. A production operator dashboard and implemented override workflow have not been verified.

## 9. Conclusion

Part E packages the Zomato Order Intelligence Platform for API serving and documents its MLOps and responsible AI controls.

The API checks, release gates, monitoring load test, drift experiment, fairness evaluation, privacy safeguards and human oversight policy provide verification evidence for the project.

The selected cancellation threshold of 0.65 is consistent across Part B, the saved model configuration, fairness evaluation and human oversight policy.

The platform is designed to support operational decisions rather than automatically reject or cancel orders. Further production validation, Docker testing and implementation of an operator override workflow remain deployment considerations.

### Risk Bands

| Risk band | Probability | Orders | Operational action |
|---|---|---:|---|
| Low | Below 0.30