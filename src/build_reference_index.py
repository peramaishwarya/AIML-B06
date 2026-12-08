
import json
from pathlib import Path

import fitz
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "data" / "reference_papers"
CHUNKS_PATH = ROOT / "data" / "reference_chunks.json"
EMBEDDINGS_PATH = ROOT / "data" / "reference_embeddings.npy"

MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 1200
OVERLAP = 200


def extract_pdf_text(pdf_path):
    pages = []

    with fitz.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()

            if text:
                pages.append({
                    "page": page_number,
                    "text": text
                })

    return pages


def split_text(text):
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - OVERLAP

    return chunks


def main():
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDFs found in: {PDF_DIR}")
        print("Add some reference-paper PDFs and run again.")
        return

    all_chunks = []

    for pdf_path in pdf_files:
        print(f"Processing: {pdf_path.name}")

        try:
            pages = extract_pdf_text(pdf_path)
        except Exception as error:
            print(f"Could not read {pdf_path.name}: {error}")
            continue

        for page in pages:
            for text in split_text(page["text"]):
                all_chunks.append({
                    "chunk_id": len(all_chunks),
                    "paper": pdf_path.name,
                    "page": page["page"],
                    "text": text
                })

    if not all_chunks:
        print("No readable text found in the reference PDFs.")
        return

    print(f"\nTotal reference chunks: {len(all_chunks)}")
    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)
    texts = [chunk["text"] for chunk in all_chunks]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    with open(CHUNKS_PATH, "w", encoding="utf-8") as file:
        json.dump(all_chunks, file, ensure_ascii=False, indent=2)

    np.save(EMBEDDINGS_PATH, np.asarray(embeddings))

    print("\nReference index created successfully!")
    print(f"Reference papers: {len(pdf_files)}")
    print(f"Readable chunks: {len(all_chunks)}")
    print(f"Embedding shape: {np.asarray(embeddings).shape}")
    print(f"Saved: {CHUNKS_PATH}")
    print(f"Saved: {EMBEDDINGS_PATH}")


if __name__ == "__main__":
    main()