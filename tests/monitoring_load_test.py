import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.main import app


def main():
    df = pd.read_csv(ROOT / "data" / "test.csv")
    train_df = pd.read_csv(ROOT / "data" / "train.csv")

    # Recreate the training-derived outlier feature
    q1 = train_df["order_value_inr"].quantile(0.25)
    q3 = train_df["order_value_inr"].quantile(0.75)
    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    df["is_value_outlier"] = (
        (df["order_value_inr"] < lower_fence)
        | (df["order_value_inr"] > upper_fence)
    ).astype(int)

    target_columns = [
        "delivery_time_min",
        "cancelled",
        "refund_issued"
    ]

    test_data = (
        df.drop(columns=target_columns)
        .dropna()
        .head(5)
    )

    assert len(test_data) == 5, "Not enough complete test rows."

    rows = (
        test_data.astype(object)
        .where(pd.notna(test_data), None)
        .to_dict(orient="records")
    )

    endpoint_latencies = {
        "/predict/eta": [],
        "/predict/cancel-risk": []
    }

    successful = 0
    failed = 0

    with TestClient(app) as client:

        for index in range(100):

            row = rows[index % len(rows)]

            for endpoint in [
                "/predict/eta",
                "/predict/cancel-risk"
            ]:

                start = time.perf_counter()

                try:
                    response = client.post(endpoint, json=row)

                    elapsed_ms = (
                        time.perf_counter() - start
                    ) * 1000

                    if response.status_code == 200:
                        successful += 1
                        endpoint_latencies[endpoint].append(
                            elapsed_ms
                        )
                    else:
                        failed += 1

                except Exception as error:
                    failed += 1
                    print(f"Request error: {error}")

        metrics_response = client.get("/monitoring/metrics")
        assert metrics_response.status_code == 200

        metrics = metrics_response.json()

    print("\n========== API LOAD TEST ==========")
    print("Total requests:", successful + failed)
    print("Successful requests:", successful)
    print("Failed requests:", failed)

    print("\n========== ENDPOINT LATENCY ==========")

    for endpoint, values in endpoint_latencies.items():

        if values:
            print(f"\n{endpoint}")
            print(f"Requests: {len(values)}")
            print(f"P50: {np.percentile(values, 50):.2f} ms")
            print(f"P95: {np.percentile(values, 95):.2f} ms")
            print(f"P99: {np.percentile(values, 99):.2f} ms")

    print("\n========== MONITORING METRICS ==========")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    assert successful == 200, "Not all 200 requests succeeded."
    assert failed == 0, "Some requests failed."

    assert metrics["total_predictions"] == 200
    assert metrics["total_errors"] == 0

    print("\nMONITORING LOAD TEST PASSED")


if __name__ == "__main__":
    main()