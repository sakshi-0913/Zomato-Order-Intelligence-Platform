
# ETA Model Residual Analysis

## Evaluation Method

- Evaluated the saved final ETA pipeline on the held-out test dataset.
- No model retraining or test-based model selection was performed.
- Residual = Actual delivery time - Predicted delivery time.
- Positive residual indicates underprediction.
- Negative residual indicates overprediction.

## Overall Test Residual Statistics

- Test orders evaluated: 2392
- Overall RMSE: 5.5866 minutes
- Overall MAE: 4.1551 minutes
- Mean residual: 0.0129 minutes
- Residual standard deviation: 5.5878 minutes

## City-Wise Residual Analysis

| City | Orders | RMSE | MAE | Residual Mean | Residual Std |
|:---|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 5.2883 | 4.09303 | -0.0166666 | 5.29339 |
| Delhi | 450 | 5.48923 | 4.04113 | 0.225636 | 5.49069 |
| Hyderabad | 426 | 5.44300 | 3.88505 | -0.112475 | 5.44823 |
| Mumbai | 525 | 5.43277 | 4.09702 | 0.219480 | 5.43351 |
| Pune | 473 | 6.25276 | 4.63924 | -0.273706 | 6.25338 |

## Distance-Wise Residual Analysis

| Distance Band | Orders | RMSE | MAE | Residual Mean | Residual Std |
|:---|---:|---:|---:|---:|---:|
| Short (<=2 km) | 540 | 4.19078 | 3.37569 | 0.036622 | 4.19451 |
| Medium (>2 to 5 km) | 1075 | 4.79464 | 3.79909 | 0.00533448 | 4.79687 |
| Long (>5 km) | 686 | 5.68847 | 4.50919 | -0.175094 | 5.68992 |
| Missing Distance | 91 | 14.16545 | 10.31676 | 1.37755 | 14.17640 |

## Distance Error Interpretation

RMSE increases consistently across the short, medium, and long distance bands (4.19, 4.79, and 5.69 minutes respectively). This widening error pattern indicates that longer-distance estimates are less reliable.

Therefore, ETA estimates for longer-distance orders should be presented with greater uncertainty rather than as equally reliable estimates across all distance groups.

Missing-distance orders are reported separately and excluded from the short, medium, and long distance bands.
Residual standard deviation also increases from 4.19 minutes for short-distance orders to 4.80 minutes for medium-distance orders and 5.69 minutes for long-distance orders, confirming the widening error spread.
## Business Interpretation

A typical prediction is off by approximately 4.16 minutes on average, measured using MAE on the test dataset.

## Least Reliable Segment

Pune has the highest city-wise RMSE of 6.2528 minutes across 473 orders.

Orders with missing distance information have the highest distance-segment RMSE of 14.1655 minutes across 91 orders.

## Limitations

The model is least reliable for orders with missing distance information, which have an RMSE of 14.1655 minutes; among cities, Pune has the highest RMSE of 6.2528 minutes.

The model was evaluated on one held-out test dataset, so its performance may vary across future orders, cities, and changing operating conditions.

## Saved Model Artifact

- Path: `models/eta_pipeline.joblib`
- Size: 15,735 bytes (0.0150 MB)
- SHA-256: `ebec6ebb123ddd5bbb503402fa845c9ee49f14695d009fb22c898160865c2171`
- Only load model artifacts from trusted sources. Never load a model file from an untrusted source.

## Output Files

- `eta_test_residuals.csv`
- `eta_residual_summary.csv`
- `eta_residual_by_city.csv`
- `eta_residual_by_distance.csv`
