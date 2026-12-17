# ============================================================
# ZOMATO ORDER INTELLIGENCE PLATFORM
# PART B - STAGE 3: NEURAL NETWORK CHALLENGER
# TASKS 17 TO 21
# ============================================================

import sys
import json
import copy
import random
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

# Make project root available for loading saved Stage 2 pipeline
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

TARGET = "cancelled"

SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 8

FN_COST = 120
FP_COST = 15

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 65)
print("PART B - STAGE 3: NEURAL NETWORK CHALLENGER")
print("=" * 65)

print("Device:", DEVICE)
print("PyTorch version:", torch.__version__)

# ============================================================
# 2. LOAD DATA AND STAGE 2 ARTIFACTS
# ============================================================

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

assert TARGET in train.columns
assert TARGET in test.columns

y_train = train[TARGET].astype(int).to_numpy()
y_test = test[TARGET].astype(int).to_numpy()

X_train_raw = train.drop(columns=[TARGET]).copy()
X_test_raw = test.drop(columns=[TARGET]).copy()

# Load the fitted Stage 2 pipeline.
# This reuses the SAME feature engineering and preprocessing.

stage2_path = MODEL_DIR / "cancel_pipeline.joblib"

assert stage2_path.exists(), (
    "Run scripts/partB_cancel.py first. " "Stage 2 pipeline is missing."
)

stage2_pipeline = joblib.load(stage2_path)

# Load Stage 2 optimized threshold.

threshold_path = MODEL_DIR / "cancel_threshold.json"

assert threshold_path.exists(), "Stage 2 cancellation threshold file is missing."

with open(threshold_path, "r", encoding="utf-8") as f:
    threshold_info = json.load(f)

stage2_threshold = float(threshold_info["threshold"])

print("\nStage 2 model:", threshold_info["model"])
print("Stage 2 threshold:", stage2_threshold)

# ============================================================
# 3. REUSE STAGE 2 FEATURE ENGINEERING AND PREPROCESSING
# ============================================================

feature_engineering = stage2_pipeline.named_steps["feature_engineering"]

preprocessor = stage2_pipeline.named_steps["preprocessing"]

# Transform training and test features using fitted objects.

X_train_features = feature_engineering.transform(X_train_raw)

X_test_features = feature_engineering.transform(X_test_raw)

X_train_transformed = preprocessor.transform(X_train_features)

X_test_transformed = preprocessor.transform(X_test_features)

# Convert sparse matrices to dense arrays.

if hasattr(X_train_transformed, "toarray"):
    X_train_transformed = X_train_transformed.toarray()

if hasattr(X_test_transformed, "toarray"):
    X_test_transformed = X_test_transformed.toarray()

X_train = np.asarray(X_train_transformed, dtype=np.float32)

X_test = np.asarray(X_test_transformed, dtype=np.float32)

print("\nDATASET INFORMATION")
print("-" * 45)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)

assert X_train.shape[1] == X_test.shape[1]
assert len(X_train) == len(y_train)
assert len(X_test) == len(y_test)

print("Feature preparation PASSED!")

# ============================================================
# TASK 17: NEURAL NETWORK ARCHITECTURE
# ============================================================

print("\nTASK 17: NEURAL NETWORK ARCHITECTURE")
print("-" * 45)


class CancelMLP(nn.Module):

    def __init__(self, input_features):

        super().__init__()

        self.network = nn.Sequential(
            # Hidden layer 1
            nn.Linear(input_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            # Hidden layer 2
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            # Output layer
            nn.Linear(32, 1),
        )

        # He / Kaiming initialization

        for layer in self.network:

            if isinstance(layer, nn.Linear):

                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")

                nn.init.zeros_(layer.bias)

    def forward(self, x):

        return self.network(x)


# ============================================================
# TASK 17: PARAMETER COUNT VERIFICATION
# ============================================================

input_features = X_train.shape[1]

model = CancelMLP(input_features).to(DEVICE)

# Method 1: Manual parameter calculation

linear_params = (input_features * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)

# Batch normalization parameters:
# Each layer has scale (gamma) and shift (beta).

batchnorm_params = (64 * 2) + (32 * 2)

manual_count = linear_params + batchnorm_params

# Method 2: PyTorch parameter calculation

pytorch_count = sum(p.numel() for p in model.parameters())

print("Input features:", input_features)

print("Linear parameters:", linear_params)

print("BatchNorm parameters:", batchnorm_params)

print("Manual parameter count:", manual_count)

print("PyTorch parameter count:", pytorch_count)

assert manual_count == pytorch_count

print("PARAMETER COUNT VERIFICATION PASSED!")

# ============================================================
# TASK 18: TRAIN / VALIDATION SPLIT
# ============================================================

print("\nTASK 18: TRAIN VALIDATION SPLIT")
print("-" * 45)

train_indices, val_indices = train_test_split(
    np.arange(len(y_train)), test_size=0.20, random_state=SEED, stratify=y_train
)

X_subtrain = X_train[train_indices]

X_val = X_train[val_indices]

y_subtrain = y_train[train_indices]

y_val = y_train[val_indices]

print("Training samples:", len(X_subtrain))

print("Validation samples:", len(X_val))

print("Training cancellation rate:", y_subtrain.mean())

print("Validation cancellation rate:", y_val.mean())

# ============================================================
# TASK 18: LOSS FUNCTION AND OPTIMIZER
# ============================================================

print("\nTASK 18: LOSS AND OPTIMIZER")
print("-" * 45)

negative_count = np.sum(y_subtrain == 0)

positive_count = np.sum(y_subtrain == 1)

assert positive_count > 0

pos_weight_value = negative_count / positive_count

pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=DEVICE)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print("Positive class weight:", pos_weight_value)

print("Loss function: BCEWithLogitsLoss")

print("Optimizer: Adam")

# ============================================================
# TASK 19: DATA LOADER
# ============================================================

print("\nTASK 19: DATALOADER")
print("-" * 45)

X_train_tensor = torch.tensor(X_subtrain, dtype=torch.float32)

y_train_tensor = torch.tensor(y_subtrain.reshape(-1, 1), dtype=torch.float32)

X_val_tensor = torch.tensor(X_val, dtype=torch.float32, device=DEVICE)

y_val_tensor = torch.tensor(y_val, dtype=torch.float32, device=DEVICE)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True
)

assert len(train_loader) > 0

print("Batch size:", BATCH_SIZE)

print("Training batches:", len(train_loader))

print("Training shuffle: True")

# ============================================================
# TASK 19: EVALUATION FUNCTION
# ============================================================


def get_logits(model, X, batch_size=1024):

    model.eval()

    predictions = []

    with torch.no_grad():

        for start in range(0, len(X), batch_size):

            batch = torch.as_tensor(
                X[start : start + batch_size], dtype=torch.float32, device=DEVICE
            )

            logits = model(batch)

            predictions.append(logits.cpu().numpy().reshape(-1))

    return np.concatenate(predictions)


def get_pr_auc(y_true, logits):

    probabilities = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))

    return average_precision_score(y_true, probabilities)


# ============================================================
# TASK 20: SCHEDULER AND EARLY STOPPING
# ============================================================

print("\nTASK 20: TRAINING NEURAL NETWORK")
print("=" * 65)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=3, min_lr=0.00001
)

best_val_pr_auc = -np.inf
best_validation_logits = None

best_epoch = 0

epochs_without_improvement = 0

history = []

checkpoint_path = MODEL_DIR / "cancel_mlp.pt"

# ============================================================
# TASK 19 AND 20: TRAINING LOOP
# ============================================================

for epoch in range(1, MAX_EPOCHS + 1):

    model.train()

    total_loss = 0.0

    total_samples = 0

    for batch_X, batch_y in train_loader:

        batch_X = batch_X.to(DEVICE)

        batch_y = batch_y.to(DEVICE)

        # STEP 1: Zero gradients

        optimizer.zero_grad()

        # STEP 2: Forward pass

        logits = model(batch_X)

        # STEP 3: Calculate loss

        loss = criterion(logits, batch_y)

        # STEP 4: Backward pass

        loss.backward()

        # STEP 5: Optimizer update

        optimizer.step()

        total_loss += loss.item() * len(batch_X)

        total_samples += len(batch_X)

    train_loss = total_loss / total_samples

    # Validation without gradient tracking

    val_logits = get_logits(model, X_val)

    val_pr_auc = get_pr_auc(y_val, val_logits)

    # Scheduler monitors validation PR-AUC

    scheduler.step(val_pr_auc)

    current_lr = optimizer.param_groups[0]["lr"]

    history.append(
        {
            "Epoch": epoch,
            "Training_Loss": train_loss,
            "Validation_PR_AUC": val_pr_auc,
            "Learning_Rate": current_lr,
        }
    )

    print(
        f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
        f"Loss: {train_loss:.5f} | "
        f"Val PR-AUC: {val_pr_auc:.5f} | "
        f"LR: {current_lr:.7f}"
    )

    # Save best model

    if val_pr_auc > best_val_pr_auc:

        best_val_pr_auc = val_pr_auc

        best_epoch = epoch

        epochs_without_improvement = 0

        torch.save(model.state_dict(), checkpoint_path)
        best_validation_logits = val_logits.copy()

    else:

        epochs_without_improvement += 1

    # Early stopping

    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

        print("\nEARLY STOPPING TRIGGERED!")

        print("Best epoch:", best_epoch)

        break

# ============================================================
# TASK 20: RELOAD BEST CHECKPOINT
# ============================================================

# ============================================================
# TASK 20: RELOAD BEST CHECKPOINT
# ============================================================

print("\nCHECKPOINT RELOAD VERIFICATION")
print("-" * 45)

assert checkpoint_path.exists()

# Construct a fresh model
fresh_model = CancelMLP(input_features).to(DEVICE)

# Load saved checkpoint
try:
    state_dict = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
except TypeError:
    state_dict = torch.load(checkpoint_path, map_location=DEVICE)

fresh_model.load_state_dict(state_dict)
fresh_model.eval()

# Get logits after checkpoint reload
reloaded_logits = get_logits(fresh_model, X_val)

# Compare with original best-model validation logits
max_logit_difference = np.max(np.abs(best_validation_logits - reloaded_logits))

print("Best epoch:", best_epoch)
print("Best validation PR-AUC:", best_val_pr_auc)
print("Maximum logit difference:", max_logit_difference)

assert max_logit_difference <= 1e-6

print("CHECKPOINT RELOAD ASSERTION PASSED!")

# ============================================================
# TASK 21: BUSINESS COST AND THRESHOLD
# ============================================================


def business_cost(y_true, predictions):

    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()

    total_cost = FN_COST * fn + FP_COST * fp

    return (total_cost / len(y_true)) * 1000


# Select neural network threshold using validation only.

val_prob = 1 / (1 + np.exp(-np.clip(reloaded_logits, -50, 50)))

thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)

threshold_results = []

for threshold in thresholds:

    predictions = (val_prob >= threshold).astype(int)

    cost = business_cost(y_val, predictions)

    threshold_results.append({"Threshold": threshold, "Cost": cost})

threshold_df = pd.DataFrame(threshold_results)

best_nn_threshold = float(threshold_df.loc[threshold_df["Cost"].idxmin(), "Threshold"])

print("\nNEURAL NETWORK VALIDATION THRESHOLD")

print("Selected threshold:", best_nn_threshold)

# ============================================================
# TASK 21: TEST SET EVALUATION
# ============================================================

print("\nTASK 21: MODEL COMPARISON")
print("=" * 65)

# Neural network predictions on untouched test set

nn_test_logits = get_logits(fresh_model, X_test)

nn_test_prob = 1 / (1 + np.exp(-np.clip(nn_test_logits, -50, 50)))

nn_test_pred = (nn_test_prob >= best_nn_threshold).astype(int)

# Stage 2 predictions on the SAME test set

stage2_test_prob = stage2_pipeline.predict_proba(X_test_raw)[:, 1]

stage2_test_pred = (stage2_test_prob >= stage2_threshold).astype(int)

# ============================================================
# METRIC CALCULATION
# ============================================================


def evaluate_model(name, y_true, probabilities, predictions):

    return {
        "Model": name,
        "PR_AUC": average_precision_score(y_true, probabilities),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Cost_INR_per_1000": business_cost(y_true, predictions),
    }


stage2_metrics = evaluate_model(
    "Stage 2 Best Model", y_test, stage2_test_prob, stage2_test_pred
)

neural_metrics = evaluate_model("Neural Network", y_test, nn_test_prob, nn_test_pred)

comparison_df = pd.DataFrame([stage2_metrics, neural_metrics])

print("\nFINAL TEST COMPARISON")

print(comparison_df.to_string(index=False))

print("\nStage 2 threshold:", stage2_threshold)

print("Neural threshold:", best_nn_threshold)

# ============================================================
# TASK 21: MODEL RECOMMENDATION
# ============================================================

stage2_cost = stage2_metrics["Cost_INR_per_1000"]

nn_cost = neural_metrics["Cost_INR_per_1000"]

stage2_pr = stage2_metrics["PR_AUC"]

nn_pr = neural_metrics["PR_AUC"]

if nn_cost < stage2_cost and nn_pr >= stage2_pr:

    recommendation = (
        "The neural network is the preferred candidate because "
        "it achieves a lower operating cost and at least matches "
        "the Stage 2 model in PR-AUC. However, it is less "
        "interpretable and requires additional monitoring."
    )

elif stage2_cost <= nn_cost and stage2_pr >= nn_pr:

    recommendation = (
        "The Stage 2 model should be served because it achieves "
        "at least as good PR-AUC and a lower or equal operating "
        "cost. It also has an advantage in interpretability "
        "through its tree-based or SHAP explanations."
    )

else:

    recommendation = (
        "The models show a trade-off between PR-AUC and "
        "operating cost. The Stage 2 model remains the safer "
        "default because it has an established threshold and "
        "SHAP-based explanations. The neural challenger should "
        "not replace it without further operational validation."
    )

# ============================================================
# SAVE FINAL REPORT
# ============================================================

history_df = pd.DataFrame(history)

report_path = REPORT_DIR / "partB_neural_challenger.md"

report = f"""
# Part B - Stage 3: Neural Network Challenger

## 1. Dataset

- Training samples: {len(X_train)}
- Test samples: {len(X_test)}
- Input features: {input_features}
- Training-validation split: 80:20
- Random seed: {SEED}
- Device: {DEVICE}

## 2. Neural Network Architecture

Input layer: {input_features}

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
| Manual calculation | {manual_count} |
| PyTorch calculation | {pytorch_count} |

Assertion: PASSED

## 4. Training Configuration

- Loss: BCEWithLogitsLoss
- Positive class weight: {pos_weight_value:.5f}
- Optimizer: Adam
- Initial learning rate: 0.001
- Batch size: {BATCH_SIZE}
- Scheduler: ReduceLROnPlateau
- Scheduler factor: 0.5
- Scheduler patience: 3
- Early stopping patience: {EARLY_STOPPING_PATIENCE}
- Maximum epochs: {MAX_EPOCHS}

## 5. Training History

{history_df.to_markdown(index=False)}

Best epoch: {best_epoch}

Best validation PR-AUC: {best_val_pr_auc:.6f}

## 6. Checkpoint Verification

- Saved checkpoint: models/cancel_mlp.pt
- Maximum logit difference: {max_logit_difference:.10f}
- Required tolerance: 1e-6
- Reload assertion: PASSED

## 7. Threshold Selection

Stage 2 threshold: {stage2_threshold}

Neural network validation threshold: {best_nn_threshold}

The neural network threshold was selected using validation
predictions only. The test set was not used for threshold tuning.

## 8. Test Set Model Comparison

Both models were evaluated on the same untouched test set.

| Model | PR-AUC | Recall | Precision | Cost INR/1000 |
|---|---:|---:|---:|---:|
| Stage 2 Best Model | {stage2_metrics['PR_AUC']:.5f} | {stage2_metrics['Recall']:.5f} | {stage2_metrics['Precision']:.5f} | {stage2_metrics['Cost_INR_per_1000']:.2f} |
| Neural Network | {neural_metrics['PR_AUC']:.5f} | {neural_metrics['Recall']:.5f} | {neural_metrics['Precision']:.5f} | {neural_metrics['Cost_INR_per_1000']:.2f} |

## 9. Recommendation

{recommendation}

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
"""

report_path.write_text(report, encoding="utf-8")

# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 65)

print("STAGE 3 EXECUTION COMPLETED")

print("=" * 65)

print("\nBest epoch:", best_epoch)

print("Best validation PR-AUC:", round(best_val_pr_auc, 5))

print("Neural threshold:", best_nn_threshold)

print("\nGenerated files:")

print("models/cancel_mlp.pt")

print("reports/partB_neural_challenger.md")

print("\nALL STAGE 3 TASKS EXECUTED!")
