import json
import numpy as np
import pandas as pd
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from src.features import build_features, make_eta_preprocessor
train = pd.read_csv(ROOT / "data" / "train.csv")
target = "delivery_time_min"
X = train.drop(columns=[target])
y = train[target]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.20, random_state=42
)
freq_counts = X_train["restaurant_id"].value_counts()
X_train_fe = build_features(X_train, freq_counts)
X_val_fe = build_features(X_val, freq_counts)

configs = []
for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
    configs.append(("Ridge", {"alpha": alpha}))
for alpha in [0.001, 0.01, 0.1]:
    for ratio in [0.2, 0.5, 0.8]:
        configs.append(("ElasticNet", {"alpha": alpha, "l1_ratio": ratio}))
for depth in [10, 15]:
    for split in [2, 5]:
        configs.append(("Random Forest", {
            "n_estimators": 100,
            "max_depth": depth,
            "min_samples_split": split
        }))

results = []
for name, params in configs:
    linear = name != "Random Forest"
    prep = make_eta_preprocessor(linear=linear)
    train_matrix = prep.fit_transform(X_train_fe)
    val_matrix = prep.transform(X_val_fe)

    if name == "Ridge":
        model = Ridge(**params)
    elif name == "ElasticNet":
        model = ElasticNet(**params, max_iter=10000)
    else:
        model = RandomForestRegressor(**params, random_state=42, n_jobs=-1)

    model.fit(train_matrix, y_train)
    pred = model.predict(val_matrix)
    rmse = np.sqrt(mean_squared_error(y_val, pred))

    results.append({
        "model": name,
        "params_json": json.dumps(params, sort_keys=True),
        "val_rmse": rmse
    })
    print(name, params, "validation RMSE:", round(rmse, 5))

out = pd.DataFrame(results)
out.to_csv(ROOT / "reports" / "eta_validation_grid_results.csv", index=False)
print("\nSaved 18 validation results.")
