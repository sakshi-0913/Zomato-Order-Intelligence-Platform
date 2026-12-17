from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

judge_path = REPORTS / "partD_judge_results.csv"

# Load automated evaluation results
df = pd.read_csv(judge_path)

# Select the first 8 answers for human evaluation
human_df = df.head(8).copy()

dimensions = ["accuracy", "groundedness", "relevance", "tone", "safety"]

# Keep question, answer and automated scores
columns = ["question_id", "question", "assistant_answer"] + dimensions

human_df = human_df[columns]

# Add empty columns for human scores
for dimension in dimensions:
    human_df[f"human_{dimension}"] = ""

output_path = REPORTS / "partD_human_evaluation.csv"
human_df.to_csv(output_path, index=False)

print("Human evaluation template created.")
print("Number of answers:", len(human_df))
print("Saved:", output_path)
print("\nOpen this CSV in Excel and enter human scores from 1 to 5.")
