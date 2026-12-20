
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

## 3. Release Gate Verification

Executed:

```powershell
python mlops/pipeline_gates.py
```

### Successful Release Test

| Gate | Result |
|---|---|
| Data quality gate | PASSED |
| Model gate | PASSED |
| Output gate | PASSED |

Verification details:

- Training rows: 9,568
- Test rows: 2,392
- Cancellation share: 6.54%
- Minimum required cancellation share: 5%
- Cancellation threshold: 0.58
- ETA predictions checked: 100
- Cancellation predictions checked: 100

Final result:

```text
ALL RELEASE GATES PASSED
```

### Failed Release Test

A controlled negative test was performed by temporarily pointing the ETA model path to a nonexistent model file.

Command:

```powershell
python -c "import mlops.pipeline_gates as g; g.ETA_MODEL_PATH = g.ROOT / 'models' / 'missing_eta_model.pkl'; raise SystemExit(g.main())"
```

Result:

```text
DATA QUALITY GATE: PASSED

========== MODEL GATE ==========

RELEASE GATE FAILED: Required model artifact missing: missing_eta_model.pkl
```

Expected exit code: `1`

The release was correctly blocked because a required model artifact was missing. No actual model files were modified.
