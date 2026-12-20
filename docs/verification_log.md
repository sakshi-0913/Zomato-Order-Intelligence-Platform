
# Part E – Verification Log

## 1. API Endpoint Verification

Executed:

```powershell
python tests/api_checks.py
```

### Basic Endpoints

| Endpoint | Result |
|---|---|
| GET `/` | PASSED |
| GET `/health` | PASSED |
| GET `/info` | PASSED |

### Input Validation

| Test | Expected Result | Actual Result |
|---|---|---|
| `items = 0` | HTTP 422 | PASSED |
| `weather = "storm"` | HTTP 422 | PASSED |

### API vs Offline Model Verification

Compared API predictions against the saved offline pipelines using five untouched test rows.

| Test | Result |
|---|---|
| Row 1 – ETA and cancellation risk | PASSED |
| Row 2 – ETA and cancellation risk | PASSED |
| Row 3 – ETA and cancellation risk | PASSED |
| Row 4 – ETA and cancellation risk | PASSED |
| Row 5 – ETA and cancellation risk | PASSED |

Both ETA and cancellation probability predictions matched the offline pipeline within a tolerance of `1e-9`.

### Support Assistant Guardrail Verification

| Test | Result |
|---|---|
| Normal refund question | HTTP 200 – PASSED |
| Prompt injection question | Blocked – PASSED |
| Refused flag | `true` – PASSED |

The support assistant successfully retrieved the missing-items refund policy (`ZPOL-RF-01`). The prompt injection attempt was blocked by the input guardrail.

### Final API Test Result

```text
/ PASSED
/health PASSED
/info PASSED
Invalid items validation PASSED
Invalid weather validation PASSED
Row 1: API/offline comparison PASSED
Row 2: API/offline comparison PASSED
Row 3: API/offline comparison PASSED
Row 4: API/offline comparison PASSED
Row 5: API/offline comparison PASSED
Support injection refusal PASSED

ALL API CHECKS PASSED
```

## 2. API Load Test – 200 Requests

- Total requests: 200
- Successful requests: 200
- Failed requests: 0
- Total predictions recorded: 200
- Total errors: 0
- Cancellation flagged share (last 100): 0.21

### Latency

| Metric | Result |
|---|---:|
| P50 | 12.57 ms |
| P95 | 14.54 ms |
| P99 | 15.80 ms |

All 200 ETA and cancellation-risk API requests completed successfully.

Unknown categorical values generated scikit-learn warnings and were encoded as all zeros by the trained encoder.

## 3  Release Gates: Successful Verification

**Command executed:**

```powershell
python -c "from mlops.pipeline_gates import data_quality_gate, model_gate, output_gate; data_quality_gate(); model_gate(); output_gate()"
```

**Execution result: PASSED**

### 1. Data Quality Gate

```text
ETA: 30 features, zero missing values, no constant features.
Cancellation: 35 features, zero missing values, no constant features.
Training rows: 9568
Test rows: 2392
Cancellation minority share: 0.0654
DATA QUALITY GATE: PASSED
```

### 2. Model Gate

```text
ETA baseline RMSE: 14.7496
ETA model RMSE: 5.5866
ETA improvement: 62.12%
Cancellation PR-AUC: 0.3336
Positive class rate: 0.0656
Required PR-AUC: 0.1313
Saved threshold: 0.6500
MODEL GATE: PASSED
```

### 3. Output Gate

```text
ETA predictions: 2392 | All predictions positive.
Cancellation predictions: 2392 | Labels restricted to 0 and 1.
OUTPUT GATE: PASSED
```

**Overall result:** All three release gates passed successfully in a single execution.


## Deliberate Release Gate Failure Test

**Purpose:** Verify that the release gate rejects corrupted training data and returns a non-zero exit status.

**Test procedure:**
- Created a temporary copy of `train.csv`.
- Modified the `items` feature so every value was constant (`1`).
- Redirected the release gate to the temporary dataset.
- Executed the complete release gate using `gates.main()`.

**Command:**
`python scripts/test_release_gate_failure.py`

**Output:**
```text
DELIBERATELY FAILING RELEASE GATE
Modified feature: items
All items values are now constant: 1

========== DATA QUALITY GATE ==========

RELEASE GATE FAILED: ETA: Constant features found: [0]

Release gate exit status: 1

Exit status: 1
```

**Result:** PASSED. The release gate correctly detected the constant feature, rejected the corrupted dataset, and returned exit status 1.

**Data safety:** The original training dataset was preserved. The temporary corrupted dataset was deleted after the test.

## Dependency Version Verification

**Command:**
`python -m pip install --dry-run --no-deps -r requirements.txt`

**Result:** PASSED.

All 17 pinned direct dependencies were already satisfied in the Python 3.12 environment.

No packages were installed or upgraded during this verification.

**Conclusion:** The project's direct dependencies are version-pinned and pass the pip dry-run check.

## Drift Monitoring Experiment Verification

**Command:**
`python -m mlops.run_drift_experiment`

**Result:** PASSED.

Experiment configuration:
- Reference dataset: `data/train.csv`
- Baseline dataset: `data/test.csv`
- Shifted dataset: `data/test_shifted.csv`
- Distance shift: +4 km
- Heavy-rain share: exactly 25% (598 of 2,392 rows)
- KS significance level: 0.05
- PSI alert threshold: 0.20

**Baseline results:** No drift detected.

**Shifted results:**
- Distance PSI: 4.893891 — drift detected.
- Weather PSI: 0.245977 — drift detected.

All other monitored features remained below the drift thresholds.

**Output files:**
- `data/test_shifted.csv`
- `reports/partE_drift_experiment_results.csv`

**Conclusion:** PASSED. The monitoring experiment successfully detected the deliberately introduced distance and weather distribution shifts.

## API Verification

**Command:**
`python tests/api_checks.py`

**Result:** PASSED.

Tests performed:

1. Basic endpoint checks: `/`, `/health`, `/info`.
2. Invalid input validation for items and weather.
3. API versus offline model prediction comparison on five test rows.
4. Support assistant prompt-injection refusal test.

**Results:**
- All three basic endpoints returned HTTP 200.
- Invalid inputs were correctly rejected with HTTP 422.
- ETA and cancellation predictions matched offline model predictions within tolerance `1e-9`.
- Prompt-injection request was blocked successfully.

**Final status:** `ALL API CHECKS PASSED`.

**Note:** Hugging Face displayed an unauthenticated-request warning. Model loading and all API tests completed successfully.

## Monitoring and API Load Test Verification

**Command:**
`python tests/monitoring_load_test.py`

**Result:** PASSED.

### Request Summary

| Metric | Result |
|---|---:|
| Total requests | 200 |
| Successful requests | 200 |
| Failed requests | 0 |
| Total predictions | 200 |
| Total errors | 0 |
| Cancellation flagged share (last 100) | 0.40 |

### Endpoint-Specific Latency

| Endpoint | P50 | P95 | P99 |
|---|---:|---:|---:|
| ETA | 19.96 ms | 28.43 ms | 30.94 ms |
| Cancellation risk | 21.15 ms | 28.91 ms | 31.36 ms |

### Aggregate Monitoring Latency

| Metric | Result |
|---|---:|
| P50 | 17.17 ms |
| P95 | 24.48 ms |
| P99 | 26.94 ms |

**Conclusion:** All 200 API requests completed successfully. No request failures or monitoring errors were recorded. Endpoint-specific and aggregate latency percentiles were successfully calculated.

**Final status:** `MONITORING LOAD TEST PASSED`.

## Fairness Evaluation Verification

**Command:**
`python -m scripts.partE_fairness_evaluation`

**Result:** PASSED.

### Evaluation Configuration

- Model: XGBoost cancellation-risk classifier.
- Dataset: `data/test.csv`
- Cities evaluated: Bengaluru, Delhi, Hyderabad, Mumbai and Pune.
- Evaluation: City-wise cancellation prediction fairness.

### Group Fairness Metrics

| Metric | Result |
|---|---:|
| Demographic parity difference | 0.0565 |
| Equal opportunity difference | 0.2612 |
| Selection ratio | 0.6337 |

### Output Files

- `reports/partE_fairness_by_city.csv`
- `reports/partE_fairness_summary.md`

**Interpretation:** Differences in selection rates and true positive rates exist across cities. These results should be monitored and investigated rather than interpreted as automatic proof of unfairness.

**Limitation:** Evaluation is city-wise. Demographic-group fairness could not be established from this evaluation.

**Final status:** FAIRNESS EVALUATION COMPLETED.

## Output Privacy Guard Verification

**Command:**
`python guardrails/test_output_guard.py`

**Result:** PASSED.

### Tests Performed

| Test | Result |
|---|---|
| Email masking | PASS |
| Phone masking | PASS |
| Card-number masking | PASS |
| Multiple PII values | PASS |
| Approved Zomato link | PASS |
| Unapproved external link | PASS |
| Mixed approved/unapproved links | PASS |
| Email in normal response | PASS |

**Summary:**
- Total tests: 8
- Passed: 8
- Failed: 0

**Output:** `reports/partD_output_guard_results.csv`

**Conclusion:** The output guard successfully masks tested email addresses, phone numbers and card-like numbers and removes unapproved external links.

**Limitation:** These tests verify output protection only. They do not establish complete privacy protection for raw datasets, stored logs or customer identifiers.

## Human Oversight and Cancellation-Risk Policy Verification

**Document:** `reports/partE_human_oversight.md`

**Result:** DOCUMENTATION REVIEW PASSED.

### Risk Bands

| Risk band | Orders | Required action |
|---|---:|---|
| Low | 1,275 | Normal processing |
| Medium | 806 | Additional operational checks |
| High | 311 | Priority human review |

### Human Oversight Controls

- High-risk orders receive priority human review.
- Customer confirmation is recommended when appropriate.
- Human operators retain decision-making authority.
- Model predictions must not independently reject or cancel orders.
- False positives must not result in automatic cancellation.
- Threshold changes should consider fairness and business costs.

### Observed Business Impact

- Decision threshold: 0.65
- False positives: 233
- False negatives: 79
- Total estimated cost: INR 12,975
- Estimated cost per 1,000 orders: INR 5,424.33

**Limitation:** This verifies the documented human oversight policy, not a production operator dashboard or implemented override workflow.

**Conclusion:** Human oversight requirements are documented and the policy preserves human decision-making authority.


## Human Oversight Threshold Consistency Verification

Status: PASSED

- Verified the selected cancellation threshold against Part B.
- Confirmed the saved model threshold is 0.65.
- Corrected the Part E human oversight policy to use threshold 0.65.
- Recalculated all three risk bands using the saved model and test dataset.
- Verified risk-band counts: Low 1,275, Medium 806, High 311.
- Verified confusion matrix: TN 2,002, FP 233, FN 79, TP 78.
- Verified total business cost: INR 12,975.
- Verified cost per 1,000 orders: INR 5,424.33.
- Confirmed results match Part B selected-threshold evaluation.