from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

retrieval = pd.read_csv(REPORTS / "partD_retrieval_comparison.csv")
judge = pd.read_csv(REPORTS / "partD_judge_results.csv")

threshold = 0.30
from app.rag_answer import answer, ABSTAIN_MESSAGE

# Evaluate each golden question at the selected threshold
threshold_results = []

for _, row in retrieval.iterrows():
    response = answer(row["question"], threshold=threshold)

    threshold_results.append(
        {
            "question_number": row["question_number"],
            "threshold_abstained": response == ABSTAIN_MESSAGE,
        }
    )

threshold_df = pd.DataFrame(threshold_results)

# Prepare judge results
judge_small = judge[["question_id", "accuracy"]].copy()

# Merge all three evaluation components
failure_df = retrieval.merge(threshold_df, on="question_number")

failure_df = failure_df.merge(
    judge_small, left_on="question_number", right_on="question_id"
)

print(
    failure_df[
        ["question_number", "reranked_hit_at_3", "threshold_abstained", "accuracy"]
    ].to_string(index=False)
)
# Save the final component failure analysis
output_path = REPORTS / "partD_component_failure_analysis.csv"

failure_df = failure_df.rename(
    columns={"reranked_hit_at_3": "retrieval_hit_at_3", "accuracy": "judge_accuracy"}
)

failure_df.to_csv(output_path, index=False)

print("\nComponent failure analysis saved:")
print(output_path)

print("\nTotal questions:", len(failure_df))
print("Retrieval misses:", (failure_df["retrieval_hit_at_3"] == 0).sum())
print("Threshold abstentions:", failure_df["threshold_abstained"].sum())
