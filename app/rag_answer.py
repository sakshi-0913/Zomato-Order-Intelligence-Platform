from pathlib import Path

from app.retrieval import dense_search, rerank_search

ROOT = Path(__file__).resolve().parent.parent

PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"

ABSTAIN_MESSAGE = (
    "I don't have information about that. "
    "Please contact support."
)

DEFAULT_THRESHOLD = 0.35


if not PROMPT_PATH.exists():
    raise FileNotFoundError(f"RAG prompt not found: {PROMPT_PATH}")

PROMPT_TEMPLATE = PROMPT_PATH.read_text(encoding="utf-8")


def build_context(results):
    return "\n\n".join(item["document"] for item in results)


def answer_with_details(question, threshold=DEFAULT_THRESHOLD):

    question = str(question).strip()

    if not question:
        return {
            "answer": "Please enter a question.",
            "refused": True,
            "sources": [],
            "threshold_guard": {
                "decision": "BLOCK",
                "reason": "Empty question"
            }
        }

    # 1. Dense retrieval and threshold check
    dense_results = dense_search(question, top_k=1)

    if not dense_results:
        return {
            "answer": ABSTAIN_MESSAGE,
            "refused": True,
            "sources": [],
            "threshold_guard": {
                "decision": "BLOCK",
                "reason": "No relevant document retrieved"
            }
        }

    top_similarity = float(dense_results[0]["score"])

    if top_similarity < threshold:
        return {
            "answer": ABSTAIN_MESSAGE,
            "refused": True,
            "sources": [],
            "threshold_guard": {
                "decision": "BLOCK",
                "similarity": top_similarity,
                "threshold": threshold,
                "reason": "Similarity below threshold"
            }
        }

    # 2. Hybrid retrieval and Cross-Encoder reranking
    results = rerank_search(question, top_k=3)

    if not results:
        return {
            "answer": ABSTAIN_MESSAGE,
            "refused": True,
            "sources": [],
            "threshold_guard": {
                "decision": "BLOCK",
                "reason": "No reranked documents available"
            }
        }

    # 3. Build grounded answer
    context = build_context(results)
    best_document = results[0]

    policy_text = best_document["document"].split(": ", 1)[-1]

    final_answer = (
        "According to help-center policy "
        f"({best_document['doc_id']}): "
        f"{policy_text}"
    )

    return {
        "answer": final_answer,
        "refused": False,
        "sources": list(dict.fromkeys(
            item["doc_id"] for item in results
        )),
        "threshold_guard": {
            "decision": "ALLOW",
            "similarity": top_similarity,
            "threshold": threshold,
            "reason": "Similarity meets threshold"
        }
    }


# Preserve the original string-returning interface for Part D scripts.
def answer(question, threshold=DEFAULT_THRESHOLD):
    return answer_with_details(question, threshold)["answer"]


if __name__ == "__main__":

    test_questions = [
        "How can I get a refund for missing food items?",
        "How long does a cancelled order refund take?",
        "What is the capital of France?",
    ]

    for question in test_questions:
        print("\nQUESTION:", question)
        print("ANSWER:", answer(question))