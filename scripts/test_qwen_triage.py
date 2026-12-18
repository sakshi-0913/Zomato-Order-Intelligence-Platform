
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from pathlib import Path

# --------------------------------------------------
# 1. MODEL AND PROJECT PATHS
# --------------------------------------------------

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

ROOT = Path(__file__).resolve().parent.parent

zero_shot_prompt = (
    ROOT / "prompts" / "triage_zero_shot.txt"
).read_text(encoding="utf-8")

few_shot_prompt = (
    ROOT / "prompts" / "triage_few_shot.txt"
).read_text(encoding="utf-8")


# --------------------------------------------------
# 2. LOAD QWEN MODEL
# --------------------------------------------------

print("Loading Qwen model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float32
)

model.eval()

print("Model loaded successfully!")


# --------------------------------------------------
# 3. SIX TEST TICKETS
# --------------------------------------------------

tickets = [
    (
        "refund",
        "My order was cancelled but I have not received my money back."
    ),
    (
        "wrong_item",
        "I ordered a veg burger but received a chicken burger."
    ),
    (
        "food_quality",
        "The food arrived spoiled and had a bad smell."
    ),
    (
        "payment_failure",
        "Money was deducted from my account but the order was not placed."
    ),
    (
        "delivery_delay",
        "My order is very late and the delivery person has not arrived."
    ),
    (
        "account",
        "I cannot log in to my account after changing my phone number."
    )
]


# --------------------------------------------------
# 4. MODEL CLASSIFICATION FUNCTION
# --------------------------------------------------

def test_model(ticket_text, prompt_template):

    prompt = prompt_template.replace(
        "{ticket_text}",
        ticket_text
    )

    messages = [
        {"role": "user", "content": prompt}
    ]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt"
    )

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=40,
            do_sample=False
        )

    generated = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    raw_output = tokenizer.decode(
        generated,
        skip_special_tokens=True
    ).strip()

    return raw_output


# --------------------------------------------------
# 5. TEST ZERO-SHOT AND FEW-SHOT PROMPTS
# --------------------------------------------------

for prompt_name, prompt_template in [
    ("ZERO-SHOT", zero_shot_prompt),
    ("FEW-SHOT", few_shot_prompt)
]:

    print("\n" + "=" * 50)
    print(prompt_name)
    print("=" * 50)

    correct = 0

    for expected, ticket in tickets:

        result = test_model(
            ticket,
            prompt_template
        )

        print("\nExpected:", expected)
        print("Ticket:", ticket)
        print("Model output:", result)

        if f'"category": "{expected}"' in result:
            correct += 1

    accuracy = correct / len(tickets)

    print("\nCorrect predictions:", correct, "/", len(tickets))
    print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nSix-category testing completed.")
