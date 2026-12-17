
from pathlib import Path

from app.retrieval import dense_search, rerank_search

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"

ABSTAIN_MESSAGE = (
    "I don't have information about that. "
    "Please contact support."
)

DEFAULT_THRESHOLD = 0.35


# --------------------------------------------------
# 2. LOAD RAG PROMPT
# --------------------------------------------------

if not PROMPT_PATH.exists():
    raise FileNotFoundError(f"RAG prompt not found: {PROMPT_PATH}")

PROMPT_TEMPLATE = PROMPT_PATH.read_text(encoding="utf-8")


# --------------------------------------------------
# 3. BUILD CONTEXT
# --------------------------------------------------

def build_context(results):
    return "\n\n".join(item["document"] for item in results)


# --------------------------------------------------
# 4. RAG ANSWER FUNCTION
# --------------------------------------------------

def answer(question, threshold=DEFAULT_THRESHOLD):

    question = str(question).strip()

    if not question:
        return "Please enter a question."

    dense_results = dense_search(question, top_k=1)

    if not dense_results:
        return ABSTAIN_MESSAGE

    top_similarity = float(dense_results[0]["score"])

    if top_similarity < threshold:
        return ABSTAIN_MESSAGE

    results = rerank_search(question, top_k=3)

    if not results:
        return ABSTAIN_MESSAGE

    context = build_context(results)
    best_document = results[0]

    policy_text = best_document["document"].split(": ", 1)[-1]

    return (
        "According to help-center policy "
        f"({best_document['doc_id']}): "
        f"{policy_text}"
    )


# --------------------------------------------------
# 5. BASIC TEST
# --------------------------------------------------

if __name__ == "__main__":

    test_questions = [
        "How can I get a refund for missing food items?",
        "How long does a cancelled order refund take?",
        "What is the capital of France?",
    ]

    for question in test_questions:
        print("\nQUESTION:", question)
        print("ANSWER:", answer(question))
