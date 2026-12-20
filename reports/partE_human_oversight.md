# Part E – Human Oversight and Cancellation-Risk Decision Policy

## 1. Objective

The cancellation-risk model provides decision support to operations teams. Its predictions should not independently trigger automatic order rejection or cancellation.

This policy defines three cancellation-risk bands and the corresponding operational actions.

## 2. Model Configuration

| Parameter | Value |
|---|---:|
| Selected model | XGBoost |
| Decision threshold | 0.58 |
| False-negative cost | INR 120 |
| False-positive cost | INR 15 |
| Evaluation dataset | data/test.csv |
| Test orders | 2,392 |

The selected threshold of 0.58 was determined using training out-of-fold probabilities in Part B.

## 3. Risk Bands and Human Actions

| Risk band | Probability | Orders | Operational action |
|---|---|---:|---|
| Low | Below 0.30 | 1,269 | Normal processing and routine monitoring |
| Medium | 0.30 to below 0.58 | 683 | Additional operational checks; verify delivery and restaurant conditions |
| High | 0.58 or above | 440 | Priority human review and proactive customer confirmation |

The 0.30 boundary is an operational review boundary selected from the Part B threshold sweep. It is not claimed to be an independently optimal threshold.

## 4. Observed Test Results by Risk Band

| Risk band | Orders | Actual cancellations | Predicted cancellations | False positives | False negatives |
|---|---:|---:|---:|---:|---:|
| Low | 1,269 | 28 | 0 | 0 | 28 |
| Medium | 683 | 35 | 0 | 0 | 35 |
| High | 440 | 94 | 440 | 346 | 0 |
| Total | 2,392 | 157 | 440 | 346 | 63 |

The high-risk group contains all 440 orders whose predicted cancellation probability meets or exceeds 0.58.

The model identifies 94 actual cancellations in this group. The other 346 orders are false positives and should not be automatically cancelled.

## 5. Human Oversight Actions

### Low Risk

- Continue normal order processing.
- Do not interrupt customers based only on a low model score.
- Continue standard operational monitoring.

### Medium Risk

- Check restaurant preparation and rider availability.
- Review unusual delivery distance or operational conditions.
- Perform additional checks without automatically cancelling the order.

### High Risk

- Send the order for priority human review.
- Proactively confirm the order with the customer when appropriate.
- Check restaurant and rider conditions.
- Allow the human operator to decide the next action.
- Do not automatically reject or cancel an order based only on the prediction.

## 6. Business Cost Analysis

False-negative cost: INR 120.

False-positive cost: INR 15.

| Error type | Count | Cost per error | Total cost |
|---|---:|---:|---:|
| False positives | 346 | INR 15 | INR 5,190 |
| False negatives | 63 | INR 120 | INR 7,560 |
| Total | 409 | | INR 12,750 |

Total test orders: 2,392.

Business cost per 1,000 orders:

INR 12,750 / 2,392 × 1,000 = INR 5,330.27.

This matches the Part B selected-threshold test result.

## 7. Orders per 1,000

| Risk band | Orders | Share of orders | Orders per 1,000 |
|---|---:|---:|---:|
| Low | 1,269 | 53.05% | 530.69 |
| Medium | 683 | 28.55% | 285.54 |
| High | 440 | 18.39% | 183.78 |
| Total | 2,392 | 100% | 1,000 |

The high-risk band therefore represents approximately 184 orders per 1,000 that would enter the priority human-review workflow.

These are observed test-set volumes, not guaranteed future operating rates.

## 8. Limitations and Responsible Use

1. Model probabilities are estimates, not guarantees that an order will be cancelled.
2. False positives must not result in automatic order rejection.
3. Human operators should have authority to override model recommendations.
4. The three bands should be monitored as operational volumes and data distributions change.
5. Threshold changes should be evaluated against both fairness metrics and false-positive/false-negative business costs.
6. Human-review capacity should be considered before deployment.

## 9. Conclusion

The three-band policy provides a structured way to use cancellation-risk predictions for operational support.

Low-risk orders continue through normal processing, medium-risk orders receive additional checks, and high-risk orders receive priority human review and proactive confirmation.

The policy preserves human decision-making and avoids treating model predictions as automatic cancellation decisions.