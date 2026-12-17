from pathlib import Path
import re
import math
from collections import Counter

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

CHROMA_PATH = ROOT / "models" / "help_center_chroma"
COLLECTION_NAME = "zomato_help_center"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# --------------------------------------------------
# 2. LOAD EMBEDDING MODEL AND CHROMA DATABASE
# --------------------------------------------------

if not CHROMA_PATH.exists():
    raise FileNotFoundError(
        f"Chroma database not found: {CHROMA_PATH}. " "Run app/build_index.py first."
    )

embedding_model = SentenceTransformer(MODEL_NAME)

client = chromadb.PersistentClient(path=str(CHROMA_PATH))

try:
    collection = client.get_collection(name=COLLECTION_NAME)
except Exception as exc:
    raise RuntimeError(
        f"Chroma collection '{COLLECTION_NAME}' not found. "
        "Run app/build_index.py first."
    ) from exc

if collection.count() == 0:
    raise ValueError("The help-center collection is empty.")

stored = collection.get(include=["documents", "metadatas"])

DOC_IDS = stored["ids"]
DOCUMENTS = stored["documents"]
METADATAS = stored["metadatas"]

# Fast lookup of document positions
DOC_INDEX = {doc_id: index for index, doc_id in enumerate(DOC_IDS)}


# --------------------------------------------------
# 3. TOKENIZATION AND BM25
# --------------------------------------------------


def tokenize(text):
    """Tokenize text using lowercase alphanumeric terms."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


TOKENIZED_DOCS = [tokenize(doc) for doc in DOCUMENTS]
DOC_LENGTHS = [len(doc) for doc in TOKENIZED_DOCS]

TOTAL_DOCS = len(TOKENIZED_DOCS)

AVG_DOC_LENGTH = sum(DOC_LENGTHS) / TOTAL_DOCS if TOTAL_DOCS > 0 else 0

DOCUMENT_FREQUENCY = Counter()

for doc in TOKENIZED_DOCS:
    for token in set(doc):
        DOCUMENT_FREQUENCY[token] += 1


def bm25_scores(query, k1=1.5, b=0.75):
    """Calculate BM25 scores for all indexed documents."""

    query_tokens = tokenize(query)
    scores = []

    for doc, doc_length in zip(TOKENIZED_DOCS, DOC_LENGTHS):

        frequencies = Counter(doc)
        score = 0.0

        for token in query_tokens:

            if token not in frequencies:
                continue

            df = DOCUMENT_FREQUENCY[token]

            idf = math.log(1 + (TOTAL_DOCS - df + 0.5) / (df + 0.5))

            tf = frequencies[token]

            denominator = tf + k1 * (1 - b + b * doc_length / AVG_DOC_LENGTH)

            score += idf * (tf * (k1 + 1) / denominator)

        scores.append(score)

    return np.asarray(scores, dtype=np.float32)


# --------------------------------------------------
# 4. DENSE COSINE RETRIEVAL
# --------------------------------------------------


def dense_search(query, top_k=10, category=None):
    """Retrieve documents using cosine similarity."""

    if not str(query).strip():
        return []

    if top_k <= 0:
        return []

    query_embedding = embedding_model.encode(
        [query], convert_to_numpy=True, normalize_embeddings=True
    ).astype(np.float32)

    query_filter = {"category": category} if category is not None else None

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, collection.count()),
        where=query_filter,
    )

    output = []

    if not results["ids"] or not results["ids"][0]:
        return output

    for doc_id, document, distance, metadata in zip(
        results["ids"][0],
        results["documents"][0],
        results["distances"][0],
        results["metadatas"][0],
    ):
        output.append(
            {
                "doc_id": doc_id,
                "document": document,
                "category": metadata["category"],
                "score": float(1.0 - distance),
            }
        )

    return output


# --------------------------------------------------
# 5. BM25 RETRIEVAL
# --------------------------------------------------


def bm25_search(query, top_k=10, category=None):
    """Retrieve documents using BM25."""

    if not str(query).strip() or top_k <= 0:
        return []

    scores = bm25_scores(query)
    ranked_indices = np.argsort(scores)[::-1]

    output = []

    for index in ranked_indices:

        metadata = METADATAS[index]

        if category is not None and metadata.get("category") != category:
            continue

        output.append(
            {
                "doc_id": DOC_IDS[index],
                "document": DOCUMENTS[index],
                "category": metadata["category"],
                "score": float(scores[index]),
            }
        )

        if len(output) >= top_k:
            break

    return output


# --------------------------------------------------
# 6. HYBRID RETRIEVAL - RECIPROCAL RANK FUSION
# --------------------------------------------------


def hybrid_search(query, top_k=10, k=60):
    """Combine dense and BM25 rankings using RRF."""

    if not str(query).strip() or top_k <= 0:
        return []

    dense_results = dense_search(query, top_k=10)
    bm25_results = bm25_search(query, top_k=10)

    rrf_scores = {}

    for rank, result in enumerate(dense_results, start=1):
        doc_id = result["doc_id"]

        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    for rank, result in enumerate(bm25_results, start=1):
        doc_id = result["doc_id"]

        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    ranked_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)

    output = []

    for doc_id in ranked_ids[:top_k]:

        index = DOC_INDEX[doc_id]

        output.append(
            {
                "doc_id": doc_id,
                "document": DOCUMENTS[index],
                "category": METADATAS[index]["category"],
                "score": float(rrf_scores[doc_id]),
            }
        )

    return output


# --------------------------------------------------
# 7. CROSS-ENCODER RERANKING
# --------------------------------------------------

_reranker = None


def rerank_search(query, top_k=10):
    """Rerank hybrid retrieval results using a cross-encoder."""

    global _reranker

    if not str(query).strip() or top_k <= 0:
        return []

    candidates = hybrid_search(query, top_k=10)

    if not candidates:
        return []

    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_NAME)

    pairs = [(query, item["document"]) for item in candidates]

    scores = _reranker.predict(pairs)

    for item, score in zip(candidates, scores):
        item["score"] = float(score)

    return sorted(candidates, key=lambda item: item["score"], reverse=True)[:top_k]


# --------------------------------------------------
# 8. BASIC MODULE TEST
# --------------------------------------------------

if __name__ == "__main__":

    test_query = "How can I get a refund for missing food items?"

    print("\nIndexed documents:", collection.count())

    print("\nDENSE RESULTS")
    for item in dense_search(test_query, top_k=3):
        print(item["doc_id"], round(item["score"], 4))

    print("\nBM25 RESULTS")
    for item in bm25_search(test_query, top_k=3):
        print(item["doc_id"], round(item["score"], 4))

    print("\nHYBRID RESULTS")
    for item in hybrid_search(test_query, top_k=3):
        print(item["doc_id"], round(item["score"], 6))

    print("\nRERANKED RESULTS")
    for item in rerank_search(test_query, top_k=3):
        print(item["doc_id"], round(item["score"], 4))

    print("\nRETRIEVAL MODULE TEST COMPLETED")
