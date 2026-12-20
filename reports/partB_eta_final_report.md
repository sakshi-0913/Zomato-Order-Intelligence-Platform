
# Final ETA Prediction Model

## Selected Model

- Model: ElasticNet
- Alpha: 0.001
- L1 ratio: 0.8
- Selection: Five-fold cross-validation

## Final Test Evaluation

- Test RMSE: 5.5866 minutes
- Test MAE: 4.1551 minutes
- Test R2: 0.8565

## Model Artifact

- Saved at: `models/eta_pipeline.joblib`
- Size: 15,735 bytes (0.0150 MB)
- SHA-256: `ebec6ebb123ddd5bbb503402fa845c9ee49f14695d009fb22c898160865c2171`

## Conclusion

The final ETA model was trained on the complete training dataset using the selected hyperparameters. Test metrics are reported as final evaluation results.

## Model Selection Rationale

The initial validation comparison identified Ridge Regression as a strong candidate, with a validation RMSE of approximately 5.4226 minutes.

The initial dedicated five-fold cross-validation search selected ElasticNet with alpha = 0.001 and l1_ratio = 0.8, achieving a mean CV RMSE of approximately 5.4171 minutes and a standard deviation of approximately 0.1702 minutes.

An expanded regularization search was subsequently conducted to evaluate Ridge, Lasso, and ElasticNet across eight logarithmically spaced alpha values. The best results were:

- Ridge: alpha = 1.9307, CV RMSE = 5.4178
- Lasso: alpha = 0.0139, CV RMSE = 5.4132
- ElasticNet: alpha = 0.0027, l1_ratio = 0.8, CV RMSE = 5.4166

The expanded search is reported as an additional regularization analysis. The previously frozen final ElasticNet model was retained, and its existing held-out test evaluation was not repeated.

The final model achieved:
- Validation RMSE: 5.4209 minutes
- Test RMSE: 5.5866 minutes
- Test MAE: 4.1551 minutes
- Test R2: 0.8565

The test dataset was kept separate from model selection and used only for final evaluation and residual analysis.

## Residual Analysis

The residual analysis is documented separately in `reports/partB_eta_residual_analysis.md`.

- Test orders evaluated: 2,392
- Overall residual mean: 0.0129 minutes
- Residual standard deviation: 5.5878 minutes
- Pune was the least reliable city, with an RMSE of 6.2528 minutes.
- RMSE increased from short to medium to long distance bands.
- The 91 orders with missing distance had an RMSE of 14.1655 minutes.
