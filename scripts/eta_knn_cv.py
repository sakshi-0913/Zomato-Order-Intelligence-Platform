
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error

from src.features import build_features, make_eta_preprocessor


ROOT = Path(__file__).resolve().parents[1]

# Load training data only. Test data is not used.
train = pd.read_csv(ROOT / "data" / "train.csv")

target = "delivery_time_min"
X = train.drop(columns=[target])
y = train[target]

# Required 5-fold CV protocol
kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Odd k values from 3 to 31
k_values = list(range(3, 32, 2))

results = []

print("KNN 5-FOLD CROSS-VALIDATION")
print("===========================")

for k in k_values:
    fold_rmse = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X), start=1):

        X_train = X.iloc[train_idx].copy()
        X_val = X.iloc[val_idx].copy()

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        # Frequency counts from this fold's training data only
        freq_counts = X_train["restaurant_id"].value_counts()

        X_train_fe = build_features(X_train, freq_counts)
        X_val_fe = build_features(X_val, freq_counts)

        # Fit preprocessing only on training fold
        preprocessor = make_eta_preprocessor(linear=True)

        X_train_processed = preprocessor.fit_transform(X_train_fe)
        X_val_processed = preprocessor.transform(X_val_fe)

        model = KNeighborsRegressor(n_neighbors=k)

        model.fit(X_train_processed, y_train)

        predictions = model.predict(X_val_processed)

        rmse = np.sqrt(mean_squared_error(y_val, predictions))
        fold_rmse.append(rmse)

    results.append({
        "k": k,
        "mean_cv_rmse": np.mean(fold_rmse),
        "std_cv_rmse": np.std(fold_rmse)
    })

    print(
        f"k={k:2d} | "
        f"Mean RMSE={np.mean(fold_rmse):.5f} | "
        f"Std RMSE={np.std(fold_rmse):.5f}"
    )

results_df = pd.DataFrame(results)

results_df.to_csv(
    ROOT / "reports" / "eta_knn_cv_results.csv",
    index=False
)

best_row = results_df.loc[results_df["mean_cv_rmse"].idxmin()]

print("\nKNN CROSS-VALIDATION TABLE")
print(results_df.to_string(index=False))

print("\nBest k:", int(best_row["k"]))
print("Best mean CV RMSE:", round(best_row["mean_cv_rmse"], 5))

print("\nSaved: reports/eta_knn_cv_results.csv")

