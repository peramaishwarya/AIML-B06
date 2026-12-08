
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    from src.llm_assessor import generate_novelty_analysis
except ModuleNotFoundError:
    from llm_assessor import generate_novelty_analysis


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

CANDIDATE_FILE = DATA / "chunks.json"
REFERENCE_FILE = DATA / "reference_chunks.json"
REFERENCE_EMBEDDINGS_FILE = DATA / "reference_embeddings.npy"
REPORT_FILE = DATA / "novelty_report.txt"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_MATCHES_PER_PAPER = 3


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_text(chunk):
    if isinstance(chunk, str):
        return chunk.strip()

    for key in ("text", "content", "chunk_text", "chunk"):
        value = chunk.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def get_source(chunk):
    if isinstance(chunk, dict):
        for key in ("source", "filename", "file", "pdf_name", "paper"):
            value = chunk.get(key)
            if value:
                return Path(str(value)).name

    return "Unknown reference paper"


def get_page(chunk):
    if isinstance(chunk, dict):
        for key in ("page", "page_number", "page_num"):
            value = chunk.get(key)
            if value is not None:
                return str(value)

    return "Unknown"


def excerpt(text, limit=450):
    text = " ".join(text.split())

    if len(text) > limit:
        return text[:limit].rsplit(" ", 1)[0] + "..."

    return text


def main():
    candidate_chunks = load_json(CANDIDATE_FILE)
    reference_chunks = load_json(REFERENCE_FILE)

    candidate_texts = [get_text(c) for c in candidate_chunks]
    reference_texts = [get_text(c) for c in reference_chunks]

    candidate_valid = [
        (i, text) for i, text in enumerate(candidate_texts) if text
    ]
    reference_valid = [
        (i, text) for i, text in enumerate(reference_texts) if text
    ]

    if not candidate_valid:
        raise ValueError("No readable text found in candidate chunks.")

    if not reference_valid:
        raise ValueError("No readable text found in reference chunks.")

    candidate_ids, candidate_texts = zip(*candidate_valid)
    reference_ids, reference_texts = zip(*reference_valid)

    if not REFERENCE_EMBEDDINGS_FILE.exists():
        raise FileNotFoundError(
            "Reference embeddings are missing. Run "
            "'python src/build_reference_index.py' first."
        )

    reference_embeddings = np.load(REFERENCE_EMBEDDINGS_FILE)

    if reference_embeddings.shape[0] != len(reference_chunks):
        raise ValueError(
            "The number of reference embeddings does not match the "
            "reference chunks. Rebuild the reference index."
        )

    # Load the same embedding model used by the indexing pipeline.
    model = SentenceTransformer(MODEL_NAME)

    candidate_embeddings = model.encode(
        list(candidate_texts),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    # Keep only embeddings for chunks containing readable text.
    reference_embeddings = reference_embeddings[
        np.array(reference_ids, dtype=int)
    ]

    # Cosine similarity because both embedding sets are normalized.
    similarity_matrix = candidate_embeddings @ reference_embeddings.T

    # Group reference chunks by their original paper.
    paper_groups = {}

    for local_ref_index, original_ref_index in enumerate(reference_ids):
        chunk = reference_chunks[original_ref_index]
        source = get_source(chunk)

        paper_groups.setdefault(source, []).append(
            (local_ref_index, original_ref_index)
        )

    report = []
    report.append("RESEARCH PAPER NOVELTY ASSESSMENT")
    report.append("=" * 60)
    report.append("")
    report.append("Assessment type: Preliminary semantic evidence analysis")
    report.append(f"Candidate chunks analysed: {len(candidate_texts)}")
    report.append(f"Reference chunks searched: {len(reference_texts)}")
    report.append(f"Reference papers available: {len(paper_groups)}")
    report.append("")
    report.append("IMPORTANT INTERPRETATION")
    report.append("-" * 60)
    report.append(
        "Similarity scores indicate how semantically related two passages "
        "are. They are NOT novelty percentages and do not prove that a "
        "research contribution is original or non-original."
    )
    report.append(
        "This report only compares the uploaded candidate against the "
        "reference papers currently indexed by the system."
    )
    report.append("")

    paper_summaries = []

    for source, group in paper_groups.items():
        pairs = []

        for candidate_local_index, candidate_original_index in enumerate(
            candidate_ids
        ):
            for reference_local_index, reference_original_index in group:
                score = float(
                    similarity_matrix[
                        candidate_local_index, reference_local_index
                    ]
                )

                pairs.append({
                    "score": score,
                    "candidate_local": candidate_local_index,
                    "candidate_original": candidate_original_index,
                    "reference_local": reference_local_index,
                    "reference_original": reference_original_index
                })

        pairs.sort(key=lambda item: item["score"], reverse=True)

        # Select diverse evidence: avoid repeatedly using the same
        # candidate passage or the same reference passage.
        selected = []
        used_candidate_chunks = set()
        used_reference_chunks = set()

        for pair in pairs:
            candidate_id = pair["candidate_original"]
            reference_id = pair["reference_original"]

            if candidate_id in used_candidate_chunks:
                continue

            if reference_id in used_reference_chunks:
                continue

            selected.append(pair)
            used_candidate_chunks.add(candidate_id)
            used_reference_chunks.add(reference_id)

            if len(selected) == TOP_MATCHES_PER_PAPER:
                break

        if not selected:
            continue

        paper_summaries.append({
            "source": source,
            "best_score": selected[0]["score"],
            "matches": selected
        })

    paper_summaries.sort(
        key=lambda item: item["best_score"],
        reverse=True
    )

    report.append("REFERENCE-PAPER COMPARISONS")
    report.append("=" * 60)

    for rank, paper in enumerate(paper_summaries, start=1):
        report.append("")
        report.append(f"{rank}. Reference: {paper['source']}")
        report.append(
            f"   Strongest passage similarity: {paper['best_score']:.4f}"
        )
        report.append("")

        for match_number, match in enumerate(paper["matches"], start=1):
            candidate_chunk = candidate_chunks[
                match["candidate_original"]
            ]
            reference_chunk = reference_chunks[
                match["reference_original"]
            ]

            report.append(f"   Evidence match {match_number}")
            report.append(f"   Similarity: {match['score']:.4f}")
            report.append(
                f"   Candidate page: {get_page(candidate_chunk)}"
            )
            report.append(
                f"   Reference page: {get_page(reference_chunk)}"
            )
            report.append(
                "   Candidate passage: "
                + excerpt(
                    get_text(candidate_chunk),
                    300
                )
            )
            report.append(
                "   Reference passage: "
                + excerpt(
                    get_text(reference_chunk),
                    300
                )
            )
            report.append("")

    report.append("")
    
    report.append("")
    report.append("LLM-ASSISTED PRELIMINARY ANALYSIS")
    report.append("=" * 60)

    candidate_evidence = []
    reference_evidence = []
    seen_candidate_chunks = set()

    # Use only the five strongest reference-paper matches.
    for paper in paper_summaries[:5]:
        for match in paper["matches"][:2]:
            candidate_id = match["candidate_original"]
            candidate_chunk = candidate_chunks[candidate_id]

            if candidate_id not in seen_candidate_chunks:
                candidate_evidence.append(
                    "[Candidate passage] "
                    + excerpt(get_text(candidate_chunk), 500)
                )
                seen_candidate_chunks.add(candidate_id)

            reference_chunk = reference_chunks[
                match["reference_original"]
            ]

            reference_evidence.append(
                f"[Reference: {paper['source']}; "
                f"page: {get_page(reference_chunk)}; "
                f"similarity: {match['score']:.4f}] "
                + excerpt(get_text(reference_chunk), 500)
            )

    candidate_context = "\n\n".join(candidate_evidence)
    reference_context = "\n\n".join(reference_evidence)

    try:
        llm_analysis = generate_novelty_analysis(
            candidate_context,
            reference_context
        )

        report.append(llm_analysis)

    except Exception as error:
        report.append(
            "LLM analysis could not be generated. "
            "The semantic retrieval report is still available."
        )
        report.append(f"Reason: {error}")

    report.append("")
    report.append("POTENTIAL RESEARCH-GAP REVIEW")
    report.append("=" * 60)
    report.append(
        "Use the retrieved evidence to investigate these questions. "
        "They are review prompts, not automatically discovered gaps."
    )
    report.append("")
    report.append(
        "1. Objective: Does the candidate address a question not addressed "
        "by the retrieved papers?"
    )
    report.append(
        "2. Methodology: Is there a meaningful methodological difference "
        "or improvement?"
    )
    report.append(
        "3. Dataset: Does the candidate use new data, domains, or evaluation "
        "settings?"
    )
    report.append(
        "4. Evaluation: Are there new experiments, metrics, or stronger "
        "comparisons?"
    )
    report.append(
        "5. Contribution: What specific result or capability is supported "
        "by evidence but absent from the related work?"
    )
    report.append("")
    report.append("LIMITATIONS")
    report.append("-" * 60)
    report.append(
        f"The current index contains only {len(paper_groups)} reference "
        "papers. Missing relevant literature can lead to misleading "
        "conclusions about novelty."
    )
    report.append(
        "A high similarity may indicate related work, shared terminology, "
        "or a common research problem. A low similarity does not prove "
        "novelty."
    )
    report.append(
        "An expert should verify the evidence before deciding whether "
        "the candidate makes an original contribution."
    )

    report_text = "\n".join(report)
    REPORT_FILE.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"\nReport saved to: {REPORT_FILE}")


if __name__ == "__main__":
    main()