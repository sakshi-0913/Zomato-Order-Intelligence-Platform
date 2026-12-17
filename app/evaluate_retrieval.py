
from pathlib import Path
import json

import pandas as pd

from app.retrieval import (
    dense_search,
    bm25_search,
    hybrid_search,
    rerank_search
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

GOLDEN_PATH = ROOT / "data" / "golden_set.json"
REPORTS_PATH = ROOT / "reports"

REPORTS_PATH.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD GOLDEN QUESTIONS
# --------------------------------------------------

with open(GOLDEN_PATH, "r", encoding="utf-8") as file:
    golden_data = json.load(file)

assert len(golden_data) == 16, (
    f"Expected 16 golden questions, found {len(golden_data)}"
)

print("Golden questions loaded:", len(golden_data))

# --------------------------------------------------
# 3. RETRIEVAL METHODS
# --------------------------------------------------

retrievers = {
    "dense": dense_search,
    "bm25": bm25_search,
    "hybrid": hybrid_search,
    "reranked": rerank_search
}

detail_rows = []

# --------------------------------------------------
# 4. EVALUATE EACH QUESTION
# --------------------------------------------------

for question_number, item in enumerate(golden_data, start=1):

    question = item["question"]
    expected_doc_id = item["expected_doc_id"]

    print(
        f"\nEvaluating question {question_number}/16"
    )

    row = {
        "question_number": question_number,
        "question": question,
        "expected_doc_id": expected_doc_id
    }

    for method_name, search_function in retrievers.items():

        results = search_function(question, top_k=10)

        ranked_ids = [
            result["doc_id"]
            for result in results
        ]

        if expected_doc_id in ranked_ids:
            rank = ranked_ids.index(expected_doc_id) + 1
        else:
            rank = 0

        hit_at_3 = int(1 <= rank <= 3)

        reciprocal_rank = (
            1.0 / rank if rank > 0 else 0.0
        )

        row[f"{method_name}_rank"] = rank
        row[f"{method_name}_hit_at_3"] = hit_at_3
        row[f"{method_name}_reciprocal_rank"] = reciprocal_rank

        row[f"{method_name}_top_3"] = ", ".join(
            ranked_ids[:3]
        )

    detail_rows.append(row)

# --------------------------------------------------
# 5. SAVE QUESTION-LEVEL RESULTS
# --------------------------------------------------

details = pd.DataFrame(detail_rows)

details_path = REPORTS_PATH / "partD_retrieval_comparison.csv"

details.to_csv(details_path, index=False)

print("\nQuestion-level evaluation saved:", details_path)

# --------------------------------------------------
# 6. CALCULATE HIT RATE AND MRR
# --------------------------------------------------

summary_rows = []

for method_name in retrievers:

    hit_rate = details[
        f"{method_name}_hit_at_3"
    ].mean()

    mrr = details[
        f"{method_name}_reciprocal_rank"
    ].mean()

    summary_rows.append({
        "retrieval_method": method_name,
        "hit_rate_at_3": hit_rate,
        "MRR": mrr,
        "total_questions": len(details)
    })

summary = pd.DataFrame(summary_rows)

summary_path = REPORTS_PATH / "partD_retrieval_metrics.csv"

summary.to_csv(summary_path, index=False)

# --------------------------------------------------
# 7. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("RETRIEVAL EVALUATION SUMMARY")
print("=" * 65)

print(
    summary.to_string(
        index=False,
        formatters={
            "hit_rate_at_3": "{:.4f}".format,
            "MRR": "{:.4f}".format
        }
    )
)

# --------------------------------------------------
# 8. IDENTIFY RETRIEVAL FAILURES
# --------------------------------------------------

print("\n" + "=" * 65)
print("RETRIEVAL FAILURE ANALYSIS")
print("=" * 65)

failure_count = 0

for method_name in retrievers:

    misses = details[
        details[f"{method_name}_hit_at_3"] == 0
    ]

    print(f"\n{method_name.upper()} misses: {len(misses)}")

    for _, failed in misses.head(2).iterrows():

        failure_count += 1

        print("\nQuestion:", failed["question"])
        print("Expected:", failed["expected_doc_id"])
        print(
            "Top 3 retrieved:",
            failed[f"{method_name}_top_3"]
        )
        print(
            "Expected document rank:",
            failed[f"{method_name}_rank"]
        )

# --------------------------------------------------
# 9. FINAL VERIFICATION
# --------------------------------------------------

assert len(details) == 16
assert len(summary) == 4

print("\n" + "=" * 65)
print("RETRIEVAL EVALUATION COMPLETED")
print("=" * 65)

print("Questions evaluated:", len(details))
print("Methods compared:", len(summary))
print("Detailed results:", details_path)
print("Summary metrics:", summary_path)