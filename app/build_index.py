from pathlib import Path
import json
import shutil

import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

HELP_CENTER_PATH = ROOT / "data" / "help_center.json"
CHROMA_PATH = ROOT / "models" / "help_center_chroma"

COLLECTION_NAME = "zomato_help_center"


# --------------------------------------------------
# 2. MODEL CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("Loading embedding model...")

embedding_model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded.")
print("Embedding dimension:", embedding_model.get_embedding_dimension())


# --------------------------------------------------
# 3. LOAD HELP CENTER DOCUMENTS
# --------------------------------------------------

print("\nLoading help center documents...")

with open(HELP_CENTER_PATH, "r", encoding="utf-8") as file:
    help_data = json.load(file)

if not isinstance(help_data, list):
    raise ValueError("help_center.json must contain a list of documents.")

documents = []
document_ids = []
categories = []

for item in help_data:

    doc_id = str(item["doc_id"]).strip()
    text = str(item["text"]).strip()

    if not doc_id or not text:
        raise ValueError("Document ID or text is empty.")

    # Required indexed format: doc_id: text
    indexed_text = f"{doc_id}: {text}"

    documents.append(indexed_text)
    document_ids.append(doc_id)

    # Category is the two letters after ZPOL-
    category = doc_id.replace("ZPOL-", "", 1)[:2]
    categories.append(category)

assert len(documents) == 18, f"Expected 18 documents, found {len(documents)}"

assert len(set(document_ids)) == len(document_ids), "Duplicate document IDs found."

print("Documents loaded:", len(documents))
print("Longest indexed document:", max(len(doc) for doc in documents))


# --------------------------------------------------
# 4. CREATE NORMALIZED EMBEDDINGS
# --------------------------------------------------

print("\nCreating document embeddings...")

embeddings = embedding_model.encode(
    documents, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True
)

embeddings = embeddings.astype(np.float32)

# Verify embedding dimensions
assert embeddings.shape == (18, 384), f"Unexpected embedding shape: {embeddings.shape}"

# Verify normalized vectors
norms = np.linalg.norm(embeddings, axis=1)

assert np.allclose(norms, 1.0, atol=1e-6), "Embedding vectors are not normalized."

print("Embedding shape:", embeddings.shape)
print("All embeddings have unit norm.")


# --------------------------------------------------
# 5. CREATE CHROMA DATABASE
# --------------------------------------------------

print("\nCreating ChromaDB collection...")

# Remove previous index so the script can rebuild it
if CHROMA_PATH.exists():
    shutil.rmtree(CHROMA_PATH)

CHROMA_PATH.mkdir(parents=True, exist_ok=True)

client = chromadb.PersistentClient(path=str(CHROMA_PATH))

collection = client.create_collection(
    name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
)


# --------------------------------------------------
# 6. STORE DOCUMENTS AND METADATA
# --------------------------------------------------

collection.add(
    ids=document_ids,
    documents=documents,
    embeddings=embeddings.tolist(),
    metadatas=[{"category": category} for category in categories],
)

print("Documents stored:", collection.count())


# --------------------------------------------------
# 7. VERIFY STORED INDEX
# --------------------------------------------------

print("\nVerifying stored index...")

stored = collection.get(include=["documents", "metadatas", "embeddings"])

assert len(stored["ids"]) == 18
assert len(stored["documents"]) == 18
assert len(stored["metadatas"]) == 18

stored_embeddings = np.asarray(stored["embeddings"], dtype=np.float32)

assert stored_embeddings.shape == (18, 384)

stored_norms = np.linalg.norm(stored_embeddings, axis=1)

assert np.allclose(stored_norms, 1.0, atol=1e-6)

# Verify category metadata
for doc_id, metadata in zip(stored["ids"], stored["metadatas"]):
    expected_category = doc_id.replace("ZPOL-", "", 1)[:2]
    assert metadata["category"] == expected_category


# --------------------------------------------------
# 8. TEST A SAMPLE QUERY
# --------------------------------------------------

print("\nTesting retrieval...")

query = "How can I get a refund for missing food items?"

query_embedding = embedding_model.encode(
    [query], convert_to_numpy=True, normalize_embeddings=True
).astype(np.float32)

assert query_embedding.shape == (1, 384)

assert np.allclose(np.linalg.norm(query_embedding, axis=1), 1.0, atol=1e-6)

results = collection.query(query_embeddings=query_embedding.tolist(), n_results=3)

for doc_id, document, distance, metadata in zip(
    results["ids"][0],
    results["documents"][0],
    results["distances"][0],
    results["metadatas"][0],
):
    cosine_similarity = 1.0 - distance

    print("\nDocument ID:", doc_id)
    print("Category:", metadata["category"])
    print("Cosine similarity:", round(cosine_similarity, 4))
    print("Document:", document)


# --------------------------------------------------
# 9. FINAL VERIFICATION
# --------------------------------------------------

print("\n" + "=" * 55)
print("RETRIEVAL INDEX BUILD COMPLETED SUCCESSFULLY")
print("=" * 55)

print("Total documents:", collection.count())
print("Embedding dimension:", embeddings.shape[1])
print("Vector normalization: PASSED")
print("Metadata verification: PASSED")
print("Chroma distance metric: cosine")
print("Index location:", CHROMA_PATH)
