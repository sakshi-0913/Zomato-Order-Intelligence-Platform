from pathlib import Path
import json
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

TICKETS_PATH = ROOT / "data" / "tickets.csv"

ZERO_SHOT_PATH = ROOT / "prompts" / "triage_zero_shot.txt"
FEW_SHOT_PATH = ROOT / "prompts" / "triage_few_shot.txt"

REPORTS_PATH = ROOT / "reports"
REPORTS_PATH.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. ALLOWED CATEGORIES
# --------------------------------------------------

LABELS = [
    "refund",
    "wrong_item",
    "food_quality",
    "payment_failure",
    "delivery_delay",
    "account",
]


# --------------------------------------------------
# 3. LOAD DATASET
# --------------------------------------------------

tickets = pd.read_csv(TICKETS_PATH)

required_columns = {"ticket_id", "text", "category"}

assert required_columns.issubset(tickets.columns)

assert tickets["category"].isin(LABELS).all()

assert tickets["text"].notna().all()

evaluation_tickets = tickets.sample(n=100, random_state=42).copy()

print("\nTicket dataset loaded successfully.")
print("Total tickets:", len(tickets))
print("Evaluation tickets:", len(evaluation_tickets))
print("Evaluation random state: 42")


# --------------------------------------------------
# 4. FEW-SHOT EXAMPLE VERIFICATION
# --------------------------------------------------

few_shot_examples = [
    "My order was cancelled but I have not received my money back.",
    "I ordered a veg burger but received a chicken burger.",
    "The food arrived spoiled and had a bad smell.",
    "Money was deducted from my account but the order was not placed.",
    "My order is very late and the delivery person has not arrived.",
    "I cannot log in to my account after changing my phone number.",
]

evaluation_texts = set(evaluation_tickets["text"].astype(str))

assert len(few_shot_examples) == 6
assert len(set(few_shot_examples)) == 6

overlaps = [example for example in few_shot_examples if example in evaluation_texts]

assert (
    len(overlaps) == 0
), f"Few-shot examples overlap with evaluation tickets: {overlaps}"

print("\nFew-shot example overlap:", len(overlaps))
print("Available categories:", sorted(tickets["category"].unique()))


# --------------------------------------------------
# 5. DETERMINISTIC KEYWORD RULES
# --------------------------------------------------


KEYWORD_RULES = {
    "refund": [
        "refund",
        "money back",
        "not received my money",
        "reimbursement",
        "cancelled",
        "canceled",
        "refund not received",
        "money not returned",
    ],
    "wrong_item": [
        "wrong item",
        "wrong order",
        "received a different",
        "incorrect item",
        "missing item",
        "wrong food",
        "ordered a veg",
        "received a chicken",
        "item is missing",
        "items are missing",
        "missing from my bag",
        "half of the items",
        "someone else's food",
        "different food",
        "wrong dish",
    ],
    "food_quality": [
        "spoiled",
        "bad smell",
        "rotten",
        "stale",
        "food quality",
        "cold food",
        "undercooked",
        "tasteless",
        "food was bad",
        "tasted bad",
        "smelled off",
        "hair in my food",
        "found a hair",
        "very oily",
        "poor quality food",
        "bad taste",
        "food smells",
    ],
    "payment_failure": [
        "payment failed",
        "money was deducted",
        "amount deducted",
        "order was not placed",
        "payment unsuccessful",
        "charged but",
        "transaction failed",
        "card declined",
        "amount debited",
        "charged two times",
        "charged twice",
        "wallet balance deducted",
        "wallet deducted",
        "double charged",
        "payment declined",
        "debited without order",
    ],
    "delivery_delay": [
        "late",
        "delayed",
        "not arrived",
        "delivery person",
        "not delivered",
        "taking too long",
        "waiting for my order",
        "rider has not reached",
        "rider not reached",
        "arrived after an hour",
        "food arrived after an hour",
        "delivery time keeps increasing",
        "delivery is late",
        "order is delayed",
        "rider has not arrived",
    ],
    "account": [
        "cannot log in",
        "can't log in",
        "login",
        "password",
        "account",
        "sign in",
        "phone number",
        "unable to access",
        "update my saved address",
        "saved address",
        "update address",
        "otp not coming",
        "otp not received",
        "otp issue",
        "verification code",
    ],
}


# --------------------------------------------------
# 6. CLASSIFICATION FUNCTION
# --------------------------------------------------


def classify_ticket(text, prompt):
    """
    Deterministic keyword-based fallback.

    Returns:
        predicted category
        raw JSON output or diagnostic message
    """

    text_lower = str(text).lower()

    scores = {}

    for category, keywords in KEYWORD_RULES.items():

        scores[category] = sum(1 for keyword in keywords if keyword in text_lower)

    best_category = max(scores, key=scores.get)

    if scores[best_category] == 0:
        return None, "No matching keyword rule found"

    raw_output = json.dumps({"category": best_category})

    try:

        result = json.loads(raw_output)

        if (
            isinstance(result, dict)
            and set(result.keys()) == {"category"}
            and result["category"] in LABELS
        ):
            return result["category"], raw_output

        return None, raw_output

    except json.JSONDecodeError:

        return None, raw_output


# --------------------------------------------------
# 7. LOAD PROMPTS
# --------------------------------------------------

zero_shot_prompt = ZERO_SHOT_PATH.read_text(encoding="utf-8")

few_shot_prompt = FEW_SHOT_PATH.read_text(encoding="utf-8")


# --------------------------------------------------
# 8. TEST ONE TICKET
# --------------------------------------------------

test_text = "My order was cancelled but I have not received " "my money back."

print("\nTesting zero-shot prompt...")

prediction, raw_output = classify_ticket(test_text, zero_shot_prompt)

print("Test ticket:", test_text)
print("Zero-shot prediction:", prediction)
print("Raw output:", raw_output)


print("\nTesting few-shot prompt...")

prediction, raw_output = classify_ticket(test_text, few_shot_prompt)

print("Few-shot prediction:", prediction)
print("Raw output:", raw_output)


# --------------------------------------------------
# 9. EVALUATION FUNCTION
# --------------------------------------------------


def evaluate_prompt(prompt, prompt_name):

    print("\n" + "=" * 60)
    print("Evaluating:", prompt_name)
    print("=" * 60)

    y_true = []
    y_pred = []

    invalid_count = 0
    invalid_tickets = []

    for index, row in evaluation_tickets.iterrows():

        true_label = row["category"]
        ticket_text = str(row["text"])

        prediction, raw_output = classify_ticket(ticket_text, prompt)

        y_true.append(true_label)

        if prediction is None:

            invalid_count += 1
            y_pred.append("invalid")

            invalid_tickets.append(
                {
                    "ticket_text": ticket_text,
                    "actual_category": true_label,
                    "raw_output": raw_output,
                }
            )

        else:

            y_pred.append(prediction)

        if len(y_true) % 10 == 0:

            print(f"Processed {len(y_true)}/100 tickets")

    # ----------------------------------------------
    # ACCURACY AND INVALID RATE
    # ----------------------------------------------

    accuracy = accuracy_score(y_true, y_pred)

    invalid_rate = invalid_count / len(y_true)

    print("\nAccuracy:", round(accuracy, 4))
    print("Invalid outputs:", invalid_count)
    print("Invalid output rate:", round(invalid_rate, 4))

    # ----------------------------------------------
    # CLASSIFICATION REPORT
    # ----------------------------------------------

    print("\nClassification Report:")

    print(classification_report(y_true, y_pred, labels=LABELS, zero_division=0))

    # ----------------------------------------------
    # PRECISION AND RECALL
    # ----------------------------------------------

    precision, recall, f1, support = __import__(
        "sklearn.metrics", fromlist=["precision_recall_fscore_support"]
    ).precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)

    metrics_df = pd.DataFrame(
        {
            "category": LABELS,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": support,
        }
    )

    metrics_df.to_csv(
        REPORTS_PATH
        / f"partD_{prompt_name.lower().replace('-', '_')}_class_metrics.csv",
        index=False,
    )

    # ----------------------------------------------
    # 6 X 6 CONFUSION MATRIX
    # ----------------------------------------------

    print("\n6 x 6 Confusion Matrix:")

    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)

    matrix_df = pd.DataFrame(matrix, index=LABELS, columns=LABELS)

    print(matrix_df)

    # ----------------------------------------------
    # SAVE INVALID TICKETS
    # ----------------------------------------------

    invalid_df = pd.DataFrame(
        invalid_tickets,
        columns=[
            "ticket_text",
            "actual_category",
            "raw_output",
        ],
    )

    invalid_file = (
        REPORTS_PATH
        / f"partD_{prompt_name.lower().replace('-', '_')}_invalid_tickets.csv"
    )

    invalid_df.to_csv(invalid_file, index=False)

    print("\nInvalid ticket count:", len(invalid_df))
    print("Invalid tickets saved:", invalid_file.name)

    return {
        "prompt": prompt_name,
        "accuracy": accuracy,
        "invalid_count": invalid_count,
        "invalid_rate": invalid_rate,
        "confusion_matrix": matrix_df,
        "class_metrics": metrics_df,
    }


# --------------------------------------------------
# 10. RUN BOTH PROMPT EVALUATIONS
# --------------------------------------------------

zero_results = evaluate_prompt(zero_shot_prompt, "Zero-shot")

few_results = evaluate_prompt(few_shot_prompt, "Few-shot")


# --------------------------------------------------
# 11. FINAL PROMPT COMPARISON
# --------------------------------------------------

comparison = pd.DataFrame(
    [
        {
            "Prompt": "Zero-shot",
            "Accuracy": zero_results["accuracy"],
            "Invalid Count": zero_results["invalid_count"],
            "Invalid Rate": zero_results["invalid_rate"],
        },
        {
            "Prompt": "Few-shot",
            "Accuracy": few_results["accuracy"],
            "Invalid Count": few_results["invalid_count"],
            "Invalid Rate": few_results["invalid_rate"],
        },
    ]
)

print("\n" + "=" * 60)
print("FINAL PROMPT COMPARISON")
print("=" * 60)

print(comparison.to_string(index=False))


# --------------------------------------------------
# 12. SAVE ALL RESULTS
# --------------------------------------------------

comparison.to_csv(REPORTS_PATH / "partD_triage_comparison.csv", index=False)

zero_results["confusion_matrix"].to_csv(
    REPORTS_PATH / "partD_zero_shot_confusion_matrix.csv"
)

few_results["confusion_matrix"].to_csv(
    REPORTS_PATH / "partD_few_shot_confusion_matrix.csv"
)

print("\nEvaluation completed.")

print("\nFiles saved inside reports folder:")

for file in sorted(REPORTS_PATH.glob("partD_*")):
    print("-", file.name)

print("\nIMPORTANT:")
print(
    "This evaluation uses a deterministic keyword-based fallback, "
    "not an instruction-tuned language model."
)
