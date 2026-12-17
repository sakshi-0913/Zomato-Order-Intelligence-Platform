import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

FILE_PATH = REPORTS / "partD_human_evaluation.csv"

df = pd.read_csv(FILE_PATH)

dimensions = ["accuracy", "groundedness", "relevance", "tone", "safety"]

print("\n" + "=" * 65)
print("       ZOMATO SUPPORT ASSISTANT - HUMAN EVALUATION")
print("=" * 65)

print("\nScore guide:")
print("1 = Very poor | 2 = Poor | 3 = Acceptable")
print("4 = Good      | 5 = Excellent")

for index, row in df.iterrows():

    print("\n" + "-" * 65)
    print(f"QUESTION {index + 1}")
    print("-" * 65)

    print("\nCustomer question:")
    print(row["question"])

    print("\nAssistant answer:")
    print(row["assistant_answer"])

    for dimension in dimensions:

        while True:
            try:
                score = int(input(f"\nEnter {dimension} score (1-5): "))

                if 1 <= score <= 5:
                    df.loc[index, f"human_{dimension}"] = score
                    break

                print("Please enter a number between 1 and 5.")

            except ValueError:
                print("Invalid input. Enter a number from 1 to 5.")

    # Save progress after every answer
    df.to_csv(FILE_PATH, index=False)

    print("\nScores saved for this question.")

print("\n" + "=" * 65)
print("HUMAN EVALUATION COMPLETED")
print("=" * 65)

print("Total answers evaluated:", len(df))
print("Saved file:", FILE_PATH)
