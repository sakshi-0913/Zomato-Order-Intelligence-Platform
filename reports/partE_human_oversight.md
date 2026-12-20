# Part E – Human Oversight and Cancellation-Risk Decision Policy

## 1. Objective

The cancellation-risk model provides decision support to operations teams. Its predictions should not independently trigger automatic order rejection or cancellation.

This policy defines three cancellation-risk bands and the corresponding operational actions.

## 2. Model Configuration

| Parameter | Value |
|---|---:|
| Selected model | XGBoost |
| Decision threshold | 0.65 |
| False-negative cost | INR 120 |
| False-positive cost | INR 15 |
| Evaluation dataset | data/test.csv |
| Test orders | 2,392 |

The selected threshold of 0.65 was determined using training out-of-fold probabilities in Part B.

## 3. Risk Bands and Human Actions

| Risk band | Probability | Orders | Operational action |
|---|---|---:|---|
| Low | Below 0.30 | 1,275 | Normal processing and routine monitoring |
| Medium | 0.30 to below 0.65 | 806 | Additional operational checks; verify delivery and restaurant conditions |
| High | 0.65 or above | 311 | Priority human review and proactive customer confirmation |

The 0.30 boundary is an operational review boundary selected from the Part B threshold sweep. It is not claimed to be an independently optimal threshold.

The 0.65 boundary is the selected business-cost threshold used by the saved cancellation-risk model.

## 4. Observed Test Results by Risk Band

| Risk band | Orders | Actual cancellations | Predicted cancellations | False positives | False negatives |
|---|---:|---:|---:|---:|---:|
| Low | 1,275 | 27 | 0 | 0 | 27 |
| Medium | 806 | 52 | 0 | 0 | 52 |
| High | 311 | 78 | 311 | 233 | 0 |
| Total | 2,392 | 157 | 311 | 233 | 79 |

The high-risk group contains all 311 orders whose predicted cancellation probability meets or exceeds 0.65.

The model identifies 78 actual cancellations in this group. The other 233 orders are false positives and should not be automatically cancelled.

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
| False positives | 233 | INR 15 | INR 3,495 |
| False negatives | 79 | INR 120 | INR 9,480 |
| Total | 312 | | INR 12,975 |

Total test orders: 2,392.

Business cost per 1,000 orders:

INR 12,975 / 2,392 × 1,000 = INR 5,424.33.

These results match the Part B selected-threshold test result.

## 7. Orders per 1,000

| Risk band | Orders | Share of orders | Orders per 1,000 |
|---|---:|---:|---:|
| Low | 1,275 | 53.30% | 532.69 |
| Medium | 806 | 33.70% | 336.96 |
| High | 311 | 13.00% | 130.35 |
| Total | 2,392 | 100% | 1,000 |

The high-risk band therefore represents approximately 130 orders per 1,000 that would enter the priority human-review workflow.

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