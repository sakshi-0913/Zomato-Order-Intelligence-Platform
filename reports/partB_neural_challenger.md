
# Part B - Stage 3: Neural Network Challenger

## 1. Dataset

- Training samples: 9568
- Test samples: 2392
- Input features: 30
- Training-validation split: 80:20
- Random seed: 42
- Device: cpu

## 2. Neural Network Architecture

Input layer: 30

- Linear(input_features, 64)
- BatchNorm1d(64)
- ReLU()
- Linear(64, 32)
- BatchNorm1d(32)
- ReLU()
- Linear(32, 1)

He/Kaiming initialization was used for all linear layers.

## 3. Parameter Count Verification

| Method | Parameters |
|---|---:|
| Manual calculation | 4289 |
| PyTorch calculation | 4289 |

Assertion: PASSED

## 4. Training Configuration

- Loss: BCEWithLogitsLoss
- Positive class weight: 14.27745
- Optimizer: Adam
- Initial learning rate: 0.001
- Batch size: 256
- Scheduler: ReduceLROnPlateau
- Scheduler factor: 0.5
- Scheduler patience: 3
- Early stopping patience: 8
- Maximum epochs: 60

## 5. Training History

|   Epoch |   Training_Loss |   Validation_PR_AUC |   Learning_Rate |
|--------:|----------------:|--------------------:|----------------:|
|       1 |        1.34805  |            0.121404 |         0.001   |
|       2 |        1.18193  |            0.18767  |         0.001   |
|       3 |        1.11523  |            0.217701 |         0.001   |
|       4 |        1.08162  |            0.241251 |         0.001   |
|       5 |        1.0478   |            0.258594 |         0.001   |
|       6 |        1.02323  |            0.26542  |         0.001   |
|       7 |        1.0108   |            0.269324 |         0.001   |
|       8 |        0.996217 |            0.271345 |         0.001   |
|       9 |        0.978713 |            0.275566 |         0.001   |
|      10 |        0.958255 |            0.275132 |         0.001   |
|      11 |        0.937499 |            0.276963 |         0.001   |
|      12 |        0.94556  |            0.273378 |         0.001   |
|      13 |        0.92698  |            0.278664 |         0.001   |
|      14 |        0.91387  |            0.273571 |         0.001   |
|      15 |        0.905699 |            0.271266 |         0.001   |
|      16 |        0.895961 |            0.269333 |         0.001   |
|      17 |        0.882423 |            0.265679 |         0.0005  |
|      18 |        0.87054  |            0.263499 |         0.0005  |
|      19 |        0.853843 |            0.262076 |         0.0005  |
|      20 |        0.850488 |            0.258442 |         0.0005  |
|      21 |        0.839802 |            0.25803  |         0.00025 |

Best epoch: 13

Best validation PR-AUC: 0.278664

## 6. Checkpoint Verification

- Saved checkpoint: models/cancel_mlp.pt
- Maximum logit difference: 0.0000000000
- Required tolerance: 1e-6
- Reload assertion: PASSED

## 7. Threshold Selection

Stage 2 threshold: 0.1

Neural network validation threshold: 0.54

The neural network threshold was selected using validation
predictions only. The test set was not used for threshold tuning.

## 8. Test Set Model Comparison

Both models were evaluated on the same untouched test set.

| Model | PR-AUC | Recall | Precision | Cost INR/1000 |
|---|---:|---:|---:|---:|
| Stage 2 Best Model | 0.33741 | 0.60510 | 0.21940 | 5229.93 |
| Neural Network | 0.30142 | 0.65605 | 0.17253 | 5806.86 |

## 9. Recommendation

The Stage 2 model should be served because it achieves at least as good PR-AUC and a lower or equal operating cost. It also has an advantage in interpretability through its tree-based or SHAP explanations.

## 10. Generated Artifacts

- models/cancel_mlp.pt
- reports/partB_neural_challenger.md

## 11. Final Verification

- Architecture verification: PASSED
- Parameter count assertion: PASSED
- Five training steps: IMPLEMENTED
- Validation without gradients: PASSED
- Scheduler: IMPLEMENTED
- Early stopping: IMPLEMENTED
- Checkpoint reload assertion: PASSED
- Same test set comparison: COMPLETED
