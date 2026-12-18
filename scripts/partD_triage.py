
from pathlib import Path
import json
import re

import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_recall_fscore_support,
)


# ==================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

TICKETS_PATH = ROOT / "data" / "tickets.csv"

ZERO_SHOT_PATH = ROOT / "prompts" / "triage_zero_shot.txt"
FEW_SHOT_PATH = ROOT / "prompts" / "triage_few_shot.txt"

REPORTS_PATH = ROOT / "reports"
REPORTS_PATH.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 60


# ==================================================
# 2. ALLOWED CATEGORIES
# ==================================================

LABELS = [
    "refund",
    "wrong_item",
    "food_quality",
    "payment_failure",
    "delivery_delay",
    "account",
]


# ==================================================
# 3. LOAD DATASET
# ==================================================

tickets = pd.read_csv(TICKETS_PATH)

required_columns = {"ticket_id", "text", "category"}

assert required_columns.issubset(tickets.columns)
assert tickets["category"].isin(LABELS).all()
assert tickets["text"].notna().all()

evaluation_tickets = tickets.sample(
    n=100,
    random_state=42
).copy()

print("\nTicket dataset loaded successfully.")
print("Total tickets:", len(tickets))
print("Evaluation tickets:", len(evaluation_tickets))
print("Evaluation random state: 42")


# ==================================================
# 4. FEW-SHOT EXAMPLE VERIFICATION
# ==================================================

few_shot_examples = [
    "My order was cancelled but I have not received my money back.",
    "I ordered a veg burger but received a chicken burger.",
    "The food arrived spoiled and had a bad smell.",
    "Money was deducted from my account but the order was not placed.",
    "My order is very late and the delivery person has not arrived.",
    "I cannot log in to my account after changing my phone number.",
]

evaluation_texts = set(
    evaluation_tickets["text"].astype(str)
)

assert len(few_shot_examples) == 6
assert len(set(few_shot_examples)) == 6

overlaps = [
    example
    for example in few_shot_examples
    if example in evaluation_texts
]

assert len(overlaps) == 0, (
    f"Few-shot examples overlap with evaluation tickets: {overlaps}"
)

print("\nFew-shot example overlap:", len(overlaps))
print("Available categories:", sorted(tickets["category"].unique()))


# ==================================================
# 5. LOAD PROMPTS
# ==================================================

zero_shot_prompt = ZERO_SHOT_PATH.read_text(
    encoding="utf-8"
)

few_shot_prompt = FEW_SHOT_PATH.read_text(
    encoding="utf-8"
)

assert "{ticket_text}" in zero_shot_prompt
assert "{ticket_text}" in few_shot_prompt

print("\nZero-shot and few-shot prompts loaded.")


# ==================================================
# 6. LOAD QWEN MODEL ONCE
# ==================================================

print("\nLoading Qwen model...")
print("Model:", MODEL_NAME)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float32
)

model.to("cpu")
model.eval()

print("Qwen model loaded successfully!")


# ==================================================
# 7. CLASSIFICATION FUNCTION
# ==================================================

def classify_ticket(text, prompt):
    """
    Classifies one customer ticket using Qwen.

    Returns:
        predicted category or None
        raw model output
    """

    try:
        formatted_prompt = prompt.replace(
            "{ticket_text}",
            str(text)
        )

        messages = [
            {
                "role": "user",
                "content": formatted_prompt
            }
        ]

        chat_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer(
            chat_prompt,
            return_tensors="pt"
        )

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        generated_tokens = outputs[
            0
        ][inputs["input_ids"].shape[1]:]

        raw_output = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

        # Remove Markdown code fences if generated
        cleaned_output = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            raw_output.strip(),
            flags=re.IGNORECASE
        ).strip()

        # Extract and parse JSON
        result = json.loads(cleaned_output)

        # Validate exact JSON structure and category
        if (
            isinstance(result, dict)
            and set(result.keys()) == {"category"}
            and isinstance(result["category"], str)
            and result["category"] in LABELS
        ):
            return result["category"], raw_output

        return None, raw_output

    except (json.JSONDecodeError, TypeError, ValueError) as error:
        return None, f"{raw_output} | Validation error: {error}"

    except Exception as error:
        return None, f"Model inference error: {error}"



# ==================================================
# 8. TEST ONE TICKET
# ==================================================

test_text = (
    "My order was cancelled but I have not received "
    "my money back."
)

print("\nTesting zero-shot prompt...")

prediction, raw_output = classify_ticket(
    test_text,
    zero_shot_prompt
)

print("Test ticket:", test_text)
print("Zero-shot prediction:", prediction)
print("Raw output:", raw_output)


print("\nTesting few-shot prompt...")

prediction, raw_output = classify_ticket(
    test_text,
    few_shot_prompt
)

print("Few-shot prediction:", prediction)
print("Raw output:", raw_output)


# ==================================================
# 9. EVALUATION FUNCTION
# ==================================================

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

        prediction, raw_output = classify_ticket(
            ticket_text,
            prompt
        )

        y_true.append(true_label)

        if prediction is None:

            invalid_count += 1
            y_pred.append("invalid")

            invalid_tickets.append(
                {
                    "ticket_id": row["ticket_id"],
                    "ticket_text": ticket_text,
                    "actual_category": true_label,
                    "raw_output": raw_output,
                }
            )

        else:
            y_pred.append(prediction)

        if len(y_true) % 10 == 0:
            print(
                f"Processed {len(y_true)}/100 tickets"
            )

    # Accuracy includes invalid outputs as incorrect.
    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    invalid_rate = invalid_count / len(y_true)

    print("\nAccuracy:", round(accuracy, 4))
    print("Invalid outputs:", invalid_count)
    print("Invalid output rate:", round(invalid_rate, 4))

    # Classification report.
    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=LABELS,
            zero_division=0
        )
    )

    # Precision, recall and F1.
    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=LABELS,
            zero_division=0
        )
    )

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
        index=False
    )

    # Six by six confusion matrix.
    print("\n6 x 6 Confusion Matrix:")

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS
    )

    print(matrix_df)

    # Save invalid tickets.
    invalid_df = pd.DataFrame(
        invalid_tickets,
        columns=[
            "ticket_id",
            "ticket_text",
            "actual_category",
            "raw_output",
        ]
    )

    invalid_file = (
        REPORTS_PATH
        / f"partD_{prompt_name.lower().replace('-', '_')}_invalid_tickets.csv"
    )

    invalid_df.to_csv(
        invalid_file,
        index=False
    )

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


# ==================================================
# 10. RUN BOTH PROMPT EVALUATIONS
# ==================================================

zero_results = evaluate_prompt(
    zero_shot_prompt,
    "Zero-shot"
)

few_results = evaluate_prompt(
    few_shot_prompt,
    "Few-shot"
)


# ==================================================
# 11. FINAL PROMPT COMPARISON
# ==================================================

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

# Explain the observed few-shot effect.
accuracy_difference = (
    few_results["accuracy"] - zero_results["accuracy"]
)

print("\nFEW-SHOT EFFECT:")

if accuracy_difference > 0:
    print(
        f"Few-shot improved accuracy by "
        f"{accuracy_difference:.4f}."
    )
elif accuracy_difference < 0:
    print(
        f"Few-shot reduced accuracy by "
        f"{abs(accuracy_difference):.4f}."
    )
else:
    print(
        "Both prompts achieved the same accuracy."
    )


# ==================================================
# 12. SAVE ALL RESULTS
# ==================================================

comparison.to_csv(
    REPORTS_PATH / "partD_triage_comparison.csv",
    index=False
)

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


# ==================================================
# 13. FINAL MODEL INFORMATION
# ==================================================

print("\n" + "=" * 60)
print("MODEL INFORMATION")
print("=" * 60)

print("Model:", MODEL_NAME)
print("Inference: Local CPU")
print("Decoding: Greedy (do_sample=False)")
print("Evaluation tickets:", len(evaluation_tickets))
print("Random state: 42")
print("Few-shot overlap:", len(overlaps))
print("Classifier: Qwen instruction-tuned language model")
