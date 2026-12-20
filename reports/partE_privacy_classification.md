# Part E – Privacy Classification and Data Protection

## 1. Objective

This document classifies the fields present in the six CSV files and two JSON files generated for the Zomato Order Intelligence Platform.

The purpose is to identify personal data, pseudonymous identifiers, business information, operational information and reference data, and define appropriate privacy controls.

Classification is based on the available dataset schemas. Free-text fields may contain personal information and require additional content-level inspection.

## 2. Privacy Classification of CSV Files

### 2.1 restaurants.csv

| Column | Classification | Reason |
|---|---|---|
| restaurant_id | Business identifier | Identifies a restaurant record |
| cuisine | Non-personal business data | Describes restaurant cuisine |
| rating | Business data | Restaurant rating |
| avg_prep_min | Operational data | Average preparation time |
| price_tier | Business data | Restaurant price category |

### 2.2 customers.csv

| Column | Classification | Reason |
|---|---|---|
| customer_id | Pseudonymous identifier | Links customer records without directly displaying a name |
| city | Personal/location-related data | Can contribute to identifying a customer when linked with other records |
| monthly_orders | Personal behavioural data | Describes ordering frequency |
| avg_order_value_inr | Personal/financial behavioural data | Describes average customer spending |
| promo_share | Personal behavioural data | Describes promotional usage |
| late_night_share | Personal behavioural data | Describes ordering behaviour |

### 2.3 orders.csv

| Column | Classification | Reason |
|---|---|---|
| order_id | Pseudonymous transaction identifier | Identifies an order record |
| customer_id | Pseudonymous identifier | Links orders to customer records |
| restaurant_id | Business identifier | Identifies the restaurant |
| order_ts | Personal/behavioural data | Records customer ordering time |
| city | Personal/location-related data | Provides order location context |
| items | Transaction data | Number of ordered items |
| order_value_inr | Personal/financial behavioural data | Records transaction value |
| distance_km | Location-related behavioural data | Describes delivery distance |
| prep_time_min | Operational data | Restaurant preparation duration |
| rider_load | Operational data | Rider workload information |
| weather | Non-personal contextual data | Weather condition |
| payment_mode | Personal/transaction data | Describes payment method category |
| promo_used | Transaction data | Indicates promotional usage |
| delivery_time_min | Operational/transaction data | Records delivery duration |
| cancelled | Transaction data | Records cancellation outcome |
| refund_issued | Transaction data | Records refund outcome |

### 2.4 interactions.csv

| Column | Classification | Reason |
|---|---|---|
| user_id | Pseudonymous identifier | Links user interaction records |
| restaurant_id | Business identifier | Identifies the restaurant |
| rating | User-generated behavioural data | Records a user's restaurant rating |

### 2.5 tickets.csv

| Column | Classification | Reason |
|---|---|---|
| ticket_id | Pseudonymous record identifier | Identifies a support ticket |
| text | Potential personal data | Free text may contain names, phone numbers, email addresses or other identifying details |
| category | Support operational data | Describes the support issue category |

### 2.6 anomaly_truth.csv

| Column | Classification | Reason |
|---|---|---|
| order_id | Pseudonymous transaction identifier | Links an anomaly record to an order |

## 3. Privacy Classification of JSON Files

### 3.1 help_center.json

| Key | Classification | Reason |
|---|---|---|
| doc_id | Non-personal reference identifier | Identifies a help-centre document |
| text | Reference content | Contains help-centre policy information; should be checked for accidental personal information |

### 3.2 golden_set.json

| Key | Classification | Reason |
|---|---|---|
| question | Potential personal data | Free-text questions may contain identifying information |
| expected_doc_id | Non-personal reference identifier | Identifies the expected reference document |

## 4. Privacy Risks and Controls

| Privacy Risk | Control |
|---|---|
| Exposure of customer identifiers | Restrict access to customer and transaction identifiers |
| Linking customer and order records | Treat linked pseudonymous records as personal data |
| Personal information in support tickets | Apply input and output guardrails to detect and protect sensitive information |
| Personal information in free-text questions | Avoid storing unnecessary raw questions in prediction logs |
| Exposure of transaction details | Apply access controls and data minimisation |
| Unauthorised access to datasets | Restrict access to authorised project users |
| Accidental disclosure through logs | Do not log raw request bodies, customer IDs, phone numbers or email addresses |
| Excessive retention | Retain records only as long as required for the project purpose |

## 5. Pseudonymisation and Anonymisation

### Pseudonymisation

Pseudonymisation means replacing direct identifiers with artificial identifiers so that records cannot readily identify a person without additional information.

For example, a customer record may use `customer_id` instead of a customer's name.

Pseudonymised information can still be personal data because records may be linked or re-identified using additional information.

### Anonymisation

Anonymisation means irreversibly removing identifying information so that an individual cannot reasonably be identified directly or indirectly.

Pseudonymisation and anonymisation are not the same. The presence of artificial IDs does not prove that a dataset is anonymous.

## 6. Decision-Log Privacy

The prediction logging implementation records structured operational information such as:

- Timestamp
- Model version
- Endpoint
- Prediction
- Confidence value
- Prediction latency

Raw request bodies and direct customer identifiers are not included in the prediction log.

Therefore, the current prediction logging design follows data minimisation by excluding unnecessary customer information.

The system should continue to avoid logging raw support questions, email addresses, phone numbers, payment details and other sensitive information.

The current implementation excludes identifiers rather than claiming that they are pseudonymised in the logs.

## 7. Data Protection Recommendations

1. Apply least-privilege access to datasets and model artifacts.
2. Keep customer and transaction identifiers out of application logs.
3. Inspect free-text ticket and question fields for accidental personal information.
4. Apply masking or redaction before displaying potentially sensitive text.
5. Avoid collecting or retaining information that is not required for model training or evaluation.
6. Protect project files and backups from unauthorised access.
7. Review privacy controls whenever new API endpoints or logging fields are introduced.
8. Reassess privacy risks before using the models with real customer data.

## 8. Limitations

This classification is based on the available dataset schemas and field meanings.

The classification does not establish that every record is free from personal information. In particular, free-text fields require content-level inspection.

The project uses generated data for development and evaluation. Deployment with real customer data would require additional privacy, security, access-control and retention reviews.

## 9. Conclusion

The dataset contains pseudonymous identifiers, customer behavioural information, transaction information, operational information and reference content.

The prediction logging implementation avoids storing raw request bodies and direct customer identifiers. Input and output guardrails provide additional protection against sensitive information exposure.

Pseudonymised information is not automatically anonymous. Appropriate access controls, data minimisation, careful handling of free text and continued privacy monitoring are necessary for responsible system operation.

## 10. Privacy Guardrail Verification

### Input Guard Evaluation

Executed:

python guardrails/test_input_guard.py

| Metric | Result |
|---|---:|
| True positives | 10 |
| False positives | 0 |
| False negatives | 0 |
| Precision | 1.00 |
| Recall | 1.00 |

The input guard successfully detected all 10 labelled unsafe test cases.

### Output Guard Evaluation

Executed:

python guardrails/test_output_guard.py

| Test | Result |
|---|---|
| Email masking | PASS |
| Phone number masking | PASS |
| Card number masking | PASS |
| Multiple sensitive values masking | PASS |
| Approved Zomato link preservation | PASS |
| Unapproved link removal | PASS |

- Total tests: 8
- Passed: 8
- Failed: 0

Results were saved in:
- reports/partD_input_guard_results.csv
- reports/partD_output_guard_results.csv

These tests verify the implemented masking and input-blocking behaviour for the tested examples. They do not establish complete protection against every possible sensitive-data exposure.