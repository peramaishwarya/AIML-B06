import json
import numpy as np
from sentence_transformers import SentenceTransformer

input_path = "data/chunks.json"
output_path = "data/embeddings.npy"

MODEL_NAME = "all-MiniLM-L6-v2"

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)

with open(input_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

texts = [chunk["text"] for chunk in chunks]

print("Generating embeddings...")
embeddings = model.encode(
    texts,
    show_progress_bar=True,
    normalize_embeddings=True
)

embeddings = np.array(embeddings)

np.save(output_path, embeddings)

print("\nEmbedding generation completed!")
print("Number of chunks:", len(texts))
print("Embedding shape:", embeddings.shape)
print("Embeddings saved to:", output_path)