from pathlib import Path
import json
import pandas as pd

from app.retrieval import dense_search
from app.rag_answer import answer, ABSTAIN_MESSAGE

# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

GOLDEN_PATH = ROOT / "data" / "golden_set.json"
REPORTS_PATH = ROOT / "reports"

REPORTS_PATH.mkdir(parents=True, exist_ok=True)

THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

print("Threshold evaluation configuration loaded.")
# --------------------------------------------------
# 2. LOAD GOLDEN QUESTIONS
# --------------------------------------------------

with open(GOLDEN_PATH, "r", encoding="utf-8") as file:
    golden_data = json.load(file)

assert len(golden_data) == 16, f"Expected 16 golden questions, found {len(golden_data)}"

print("Golden questions loaded:", len(golden_data))


# --------------------------------------------------
# 3. OUT-OF-SCOPE QUESTIONS
# --------------------------------------------------

oos_questions = [
    # Near-domain questions (not covered by help-center policies)
    "Can I change my delivery address after the rider has delivered my order?",
    "Can I get compensation for a restaurant being closed?",
    "Can I speak directly with the delivery partner's manager?",
    # Far-domain questions
    "What is the capital of France?",
    "Who invented the telephone?",
    "Explain how photosynthesis works.",
    "What is the formula for calculating compound interest?",
    "Who won the FIFA World Cup in 2022?",
]

assert len(oos_questions) == 8

print("OOS questions loaded:", len(oos_questions))
# --------------------------------------------------
# 4. EVALUATE ALL THRESHOLDS
# --------------------------------------------------

results = []

for threshold in THRESHOLDS:

    print(f"\nEvaluating threshold: {threshold}")

    # Test 16 in-scope questions
    in_scope_answered = 0

    for item in golden_data:
        response = answer(item["question"], threshold=threshold)

        if response.strip() != ABSTAIN_MESSAGE:
            in_scope_answered += 1

    # Test 8 out-of-scope questions
    oos_abstained = 0

    for question in oos_questions:
        response = answer(question, threshold=threshold)

        if response.strip() == ABSTAIN_MESSAGE:
            oos_abstained += 1

    # Calculate evaluation metrics
    total_questions = len(golden_data) + len(oos_questions)

    abstain_share = (
        len(oos_questions) - oos_abstained + len(golden_data) - in_scope_answered
    ) / total_questions

    combined_correct = (in_scope_answered + oos_abstained) / total_questions

    results.append(
        {
            "threshold": threshold,
            "in_scope_answered": in_scope_answered,
            "oos_abstained": oos_abstained,
            "oos_abstain_rate": oos_abstained / len(oos_questions),
            "abstain_share": abstain_share,
            "combined_correct_behaviour": combined_correct,
        }
    )

print("\nAll threshold evaluations completed.")
# --------------------------------------------------
# 5. CREATE RESULTS TABLE
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("THRESHOLD EVALUATION RESULTS")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        formatters={
            "oos_abstain_rate": "{:.4f}".format,
            "abstain_share": "{:.4f}".format,
            "combined_correct_behaviour": "{:.4f}".format,
        },
    )
)


# --------------------------------------------------
# 6. SELECT BEST THRESHOLD
# --------------------------------------------------

best_row = results_df.sort_values(
    by=["combined_correct_behaviour", "threshold"], ascending=[False, True]
).iloc[0]

best_threshold = float(best_row["threshold"])

print("\nBest threshold:", best_threshold)
print("Combined correct behaviour:", round(best_row["combined_correct_behaviour"], 4))
# --------------------------------------------------
# 7. SAVE EVALUATION RESULTS
# --------------------------------------------------

results_path = REPORTS_PATH / "partD_threshold_sweep.csv"

results_df.to_csv(results_path, index=False)

best_threshold_path = REPORTS_PATH / "partD_best_threshold.txt"

best_threshold_path.write_text(
    f"Best threshold: {best_threshold}\n"
    f"Combined correct behaviour: "
    f"{best_row['combined_correct_behaviour']:.4f}\n",
    encoding="utf-8",
)

print("\n" + "=" * 65)
print("THRESHOLD EVALUATION COMPLETED")
print("=" * 65)

print("Results saved:", results_path)
print("Best threshold saved:", best_threshold_path)
