
# Part B - Stage 3: Neural Network Challenger

## 1. Dataset

- Training samples: 9568
- Test samples: 2392
- Input features: 36
- Training-validation split: 80:20
- Random seed: 42
- Device: cpu

## 2. Neural Network Architecture

Input layer: 36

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
| Manual calculation | 4673 |
| PyTorch calculation | 4673 |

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
|       1 |        1.25298  |            0.181885 |         0.001   |
|       2 |        1.12098  |            0.228901 |         0.001   |
|       3 |        1.0806   |            0.243597 |         0.001   |
|       4 |        1.04233  |            0.255049 |         0.001   |
|       5 |        1.02265  |            0.261718 |         0.001   |
|       6 |        0.996453 |            0.26269  |         0.001   |
|       7 |        0.966286 |            0.260055 |         0.001   |
|       8 |        0.957584 |            0.262092 |         0.001   |
|       9 |        0.956557 |            0.254345 |         0.001   |
|      10 |        0.924646 |            0.253398 |         0.0005  |
|      11 |        0.913964 |            0.253267 |         0.0005  |
|      12 |        0.908194 |            0.252734 |         0.0005  |
|      13 |        0.912386 |            0.252535 |         0.0005  |
|      14 |        0.903561 |            0.2477   |         0.00025 |

Best epoch: 6

Best validation PR-AUC: 0.262690

## 6. Checkpoint Verification

- Saved checkpoint: models/cancel_mlp.pt
- Maximum logit difference: 0.0000000000
- Required tolerance: 1e-6
- Reload assertion: PASSED

## 7. Threshold Selection

Stage 2 threshold: 0.58

Neural network validation threshold: 0.58

The neural network threshold was selected using validation
predictions only. The test set was not used for threshold tuning.

## 8. Test Set Model Comparison

Both models were evaluated on the same untouched test set.

| Model | PR-AUC | Recall | Precision | Cost INR/1000 |
|---|---:|---:|---:|---:|
| Stage 2 Best Model | 0.32838 | 0.59873 | 0.21364 | 5330.27 |
| Neural Network | 0.25453 | 0.56051 | 0.19341 | 5762.96 |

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
