
# Part B - Stage 3: Neural Network Challenger

## 1. Dataset

- Training samples: 9568
- Test samples: 2392
- Input features: 35
- Training-validation split: 80:20
- Random seed: 42
- Device: cpu

## 2. Neural Network Architecture

Input layer: 35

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
| Manual calculation | 4609 |
| PyTorch calculation | 4609 |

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
|       1 |        1.25433  |            0.180864 |         0.001   |
|       2 |        1.13268  |            0.225357 |         0.001   |
|       3 |        1.08596  |            0.244354 |         0.001   |
|       4 |        1.04955  |            0.256676 |         0.001   |
|       5 |        1.01784  |            0.261245 |         0.001   |
|       6 |        0.986942 |            0.269649 |         0.001   |
|       7 |        0.977079 |            0.279075 |         0.001   |
|       8 |        0.958511 |            0.273662 |         0.001   |
|       9 |        0.934676 |            0.274152 |         0.001   |
|      10 |        0.925573 |            0.268457 |         0.001   |
|      11 |        0.907546 |            0.275985 |         0.0005  |
|      12 |        0.903686 |            0.277554 |         0.0005  |
|      13 |        0.885512 |            0.273216 |         0.0005  |
|      14 |        0.881699 |            0.271669 |         0.0005  |
|      15 |        0.879972 |            0.267326 |         0.00025 |

Best epoch: 7

Best validation PR-AUC: 0.279075

## 6. Checkpoint Verification

- Saved checkpoint: models/cancel_mlp.pt
- Maximum logit difference: 0.0000000000
- Required tolerance: 1e-6
- Reload assertion: PASSED

## 7. Threshold Selection

Stage 2 threshold: 0.65

Neural network validation threshold: 0.68

The neural network threshold was selected using validation
predictions only. The test set was not used for threshold tuning.

## 8. Test Set Model Comparison

Both models were evaluated on the same untouched test set.

| Model | PR-AUC | Recall | Precision | Cost INR/1000 |
|---|---:|---:|---:|---:|
| Stage 2 Best Model | 0.33359 | 0.49682 | 0.25080 | 5424.33 |
| Neural Network | 0.30483 | 0.48408 | 0.25939 | 5424.33 |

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
