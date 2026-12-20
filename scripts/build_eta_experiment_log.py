
import ast
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

cv = pd.read_csv(ROOT / "reports" / "eta_hyperparameter_results.csv")
val = pd.read_csv(ROOT / "reports" / "eta_validation_grid_results.csv")

def normalize_params(value):
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            value = json.loads(value)
    return json.dumps(value, sort_keys=True)

cv["params_json"] = cv["Parameters"].apply(normalize_params)
val["params_json"] = val["params_json"].apply(normalize_params)

cv["model_key"] = cv["Model"].str.strip()
val["model_key"] = val["model"].str.strip()

merged = cv.merge(
    val[["model_key", "params_json", "val_rmse"]],
    on=["model_key", "params_json"],
    how="inner",
    validate="one_to_one"
)

if len(cv) != 18 or len(merged) != 18:
    raise ValueError(
        f"Expected 18 matched experiments; CV={len(cv)}, matched={len(merged)}"
    )

data_hash = hashlib.sha256(
    (ROOT / "data" / "train.csv").read_bytes()
).hexdigest().upper()

rows = []

for i, row in merged.iterrows():
    rows.append({
        "run_id": f"TUNE_{i + 1:03d}",
        "model": row["model_key"],
        "data_version": data_hash,
        "params_json": row["params_json"],
        "cv_rmse_mean": row["Mean_RMSE"],
        "cv_rmse_std": row["Std_RMSE"],
        "val_rmse": row["val_rmse"],
        "test_rmse": "",
        "test_mae": "",
        "test_r2": "",
        "notes": "Five-fold CV hyperparameter experiment; 80/20 validation evaluation."
    })

selected_params = json.dumps(
    {"alpha": 0.001, "l1_ratio": 0.8},
    sort_keys=True
)

selected = merged[
    (merged["model_key"] == "ElasticNet")
    & (merged["params_json"] == selected_params)
]

if len(selected) != 1:
    raise ValueError("Selected final ElasticNet configuration not found uniquely.")

final = selected.iloc[0]

rows.append({
    "run_id": "FINAL",
    "model": "ElasticNet",
    "data_version": data_hash,
    "params_json": selected_params,
    "cv_rmse_mean": final["Mean_RMSE"],
    "cv_rmse_std": final["Std_RMSE"],
    "val_rmse": final["val_rmse"],
    "test_rmse": 5.5866,
    "test_mae": 4.1552,
    "test_r2": 0.8565,
    "notes": "Final model trained on complete training data; test metrics copied from existing final report."
})

columns = [
    "run_id", "model", "data_version", "params_json",
    "cv_rmse_mean", "cv_rmse_std", "val_rmse",
    "test_rmse", "test_mae", "test_r2", "notes"
]

output = pd.DataFrame(rows, columns=columns)
output.to_csv(ROOT / "experiments" / "experiment_log.csv", index=False)

print("Experiment log created.")
print("Candidate experiments:", len(merged))
print("FINAL rows:", (output["run_id"] == "FINAL").sum())
print("Total rows:", len(output))
print("Data hash:", data_hash)
print(output.tail(3).to_string(index=False))
