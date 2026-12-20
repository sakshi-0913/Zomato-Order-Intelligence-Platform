from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlops.pipeline_gates as gates


original_train_path = gates.TRAIN_PATH
temporary_path = ROOT / "data" / "train_gate_failure_temp.csv"

try:
    train = pd.read_csv(original_train_path)

    # Deliberately make the items feature constant
    train["items"] = 1
    train.to_csv(temporary_path, index=False)

    gates.TRAIN_PATH = temporary_path

    print("\nDELIBERATELY FAILING RELEASE GATE")
    print("Modified feature: items")
    print("All items values are now constant: 1")

    # Run the complete release gate
    exit_code = gates.main()

    print(f"\nRelease gate exit status: {exit_code}")

    if exit_code == 0:
        print("ERROR: Corrupted data unexpectedly passed.")
        sys.exit(1)

    sys.exit(exit_code)

finally:
    gates.TRAIN_PATH = original_train_path

    if temporary_path.exists():
        temporary_path.unlink()