
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.features import build_features, make_eta_preprocessor


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

REPORTS_DIR.mkdir(exist_ok=True)


# 1. Load training data only
train_df = pd.read_csv(DATA_DIR / "train.csv")

X_train = train_df.drop(columns=["delivery_time_min"])

# Training-only restaurant frequency counts
freq_counts = X_train["restaurant_id"].value_counts().to_dict()

# 2. Feature engineering
X_features = build_features(
    X_train.copy(),
    freq_counts
)

# 3. Linear preprocessing
preprocessor = make_eta_preprocessor(linear=True)

X_processed = preprocessor.fit_transform(X_features)

# 4. Convert to dense matrix for rank calculation
if sparse.issparse(X_processed):
    X_matrix = X_processed.toarray()
else:
    X_matrix = np.asarray(X_processed)

# 5. Add intercept column
intercept = np.ones((X_matrix.shape[0], 1))

X_with_intercept = np.column_stack([
    intercept,
    X_matrix
])

# 6. Calculate rank
matrix_rank = np.linalg.matrix_rank(X_with_intercept)

total_columns = X_with_intercept.shape[1]

print("Training rows:", X_matrix.shape[0])
print("Feature columns:", X_matrix.shape[1])
print("Columns including intercept:", total_columns)
print("Design matrix rank:", matrix_rank)

if matrix_rank == total_columns:
    print("\nPASS: Design matrix has full column rank.")
else:
    print("\nFAIL: Design matrix is rank deficient.")

# 7. Save report
report = f"""# Linear Design Matrix Rank Check

- Dataset: data/train.csv
- Rows: {X_matrix.shape[0]}
- Feature columns: {X_matrix.shape[1]}
- Columns including intercept: {total_columns}
- Matrix rank: {matrix_rank}
- Full column rank: {matrix_rank == total_columns}

The intercept column was explicitly added before calculating
the matrix rank. Linear preprocessing used OneHotEncoder with
drop='first' and handle_unknown='ignore'.
"""

with open(
    REPORTS_DIR / "eta_design_matrix_rank.md",
    "w",
    encoding="utf-8"
) as f:
    f.write(report)

print("\nSaved: reports/eta_design_matrix_rank.md")
