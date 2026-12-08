import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent

CHUNKS_PATH = ROOT / "data" / "chunks.json"
EMBEDDINGS_PATH = ROOT / "data" / "embeddings.npy"

MODEL_NAME = "all-MiniLM-L6-v2"


def load_retriever():
    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    embeddings = np.load(EMBEDDINGS_PATH)

    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Mismatch: {len(chunks)} chunks, "
            f"{len(embeddings)} embeddings"
        )

    model = SentenceTransformer(MODEL_NAME)
    return chunks, embeddings, model


def retrieve_chunks(query, chunks, embeddings, model, top_k=5):
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    similarities = embeddings @ query_embedding
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "chunk_id": chunks[index]["chunk_id"],
            "section": chunks[index]["section"],
            "similarity": float(similarities[index]),
            "text": chunks[index]["text"]
        })

    return results


if __name__ == "__main__":
    print("Loading research chunks and embeddings...")
    chunks, embeddings, model = load_retriever()
    print(f"Loaded {len(chunks)} chunks successfully!")

    query = input("\nEnter a research topic or question: ").strip()

    if not query:
        print("Please enter a valid research question.")
    else:
        results = retrieve_chunks(
            query, chunks, embeddings, model, top_k=5
        )

        print("\n===== TOP RETRIEVED RESEARCH EVIDENCE =====")

        for rank, result in enumerate(results, start=1):
            print(f"\nRank: {rank}")
            print(f"Chunk ID: {result['chunk_id']}")
            print(f"Section: {result['section']}")
            print(f"Cosine similarity: {result['similarity']:.4f}")
            print(f"Text: {result['text'][:700]}")
            print("-" * 60)