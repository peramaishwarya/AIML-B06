
import json
import re
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

TEXT_FILE = DATA / "extracted_text.txt"
SECTIONS_FILE = DATA / "sections.json"
OUTPUT_FILE = DATA / "discovered_papers.json"

MAX_RESULTS = 25
TOP_RESULTS = 10
MODEL_NAME = "all-MiniLM-L6-v2"

CANDIDATE_TITLE = (
    "Evaluating and Enhancing Large Language Models "
    "for Novelty Assessment in Scholarly Publications"
)


def normalize_text(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def get_candidate_text():
    if not TEXT_FILE.exists():
        raise FileNotFoundError(
            "Candidate text not found. Run PDF extraction first."
        )

    extracted_text = TEXT_FILE.read_text(encoding="utf-8")
    abstract = ""

    if SECTIONS_FILE.exists():
        with open(SECTIONS_FILE, "r", encoding="utf-8") as file:
            sections = json.load(file)

        if isinstance(sections, dict):
            for key, value in sections.items():
                if "abstract" in key.casefold():
                    if isinstance(value, str):
                        abstract = value
                    elif isinstance(value, dict):
                        abstract = (
                            value.get("text")
                            or value.get("content")
                            or ""
                        )
                    break

    if not abstract:
        title_position = extracted_text.casefold().find(
            CANDIDATE_TITLE.casefold()
        )

        if title_position >= 0:
            abstract = extracted_text[
                title_position + len(CANDIDATE_TITLE):
            ][:2500]

        if not abstract:
            abstract = extracted_text[:2500]

    candidate_text = normalize_text(
        CANDIDATE_TITLE + " " + abstract
    )

    return candidate_text


def reconstruct_abstract(inverted_index):
    if not inverted_index:
        return ""

    words = {}

    for word, positions in inverted_index.items():
        for position in positions:
            words[position] = word

    if not words:
        return ""

    return " ".join(
        words[position]
        for position in sorted(words)
    )


def search_openalex(query):
    params = urlencode({
        "search": query,
        "per-page": MAX_RESULTS,
        "select": (
            "id,doi,title,publication_year,authorships,"
            "primary_location,open_access,cited_by_count,type,"
            "abstract_inverted_index"
        )
    })

    url = "https://api.openalex.org/works?" + params

    request = Request(
        url,
        headers={"User-Agent": "ResearchNoveltyAssessment/1.0"}
    )

    with urlopen(request, timeout=30) as response:
        data = json.loads(response.read().decode("utf-8"))

    papers = []

    for work in data.get("results", []):
        authors = [
            item.get("author", {}).get("display_name", "")
            for item in work.get("authorships", [])
        ]

        location = work.get("primary_location") or {}
        source = location.get("source") or {}
        open_access = work.get("open_access") or {}

        papers.append({
            "title": work.get("title") or "Untitled",
            "abstract": reconstruct_abstract(
                work.get("abstract_inverted_index")
            ),
            "year": work.get("publication_year"),
            "doi": work.get("doi"),
            "openalex_id": work.get("id"),
            "authors": authors,
            "venue": source.get("display_name"),
            "cited_by_count": work.get("cited_by_count", 0),
            "open_access": open_access.get("is_oa", False),
            "oa_url": open_access.get("oa_url"),
            "type": work.get("type")
        })

    return papers


def filter_papers(papers, candidate_title):
    filtered = []
    seen_ids = set()
    seen_titles = set()

    candidate_normalized = normalize_text(
        candidate_title
    ).casefold()

    for paper in papers:
        title = normalize_text(paper.get("title"))
        normalized_title = title.casefold()

        if not title or normalized_title == candidate_normalized:
            continue

        doi = normalize_text(paper.get("doi")).casefold()
        openalex_id = normalize_text(
            paper.get("openalex_id")
        ).casefold()

        identifier = doi or openalex_id

        if identifier and identifier in seen_ids:
            continue

        if normalized_title in seen_titles:
            continue

        if identifier:
            seen_ids.add(identifier)

        seen_titles.add(normalized_title)
        filtered.append(paper)

    return filtered


def rank_by_relevance(candidate_text, papers):
    if not papers:
        return papers

    model = SentenceTransformer(MODEL_NAME)

    candidate_embedding = model.encode(
        candidate_text,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    paper_texts = [
        normalize_text(
            paper["title"] + " " + paper.get("abstract", "")
        )
        for paper in papers
    ]

    paper_embeddings = model.encode(
        paper_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    similarities = np.dot(
        paper_embeddings,
        candidate_embedding
    )

    for paper, score in zip(papers, similarities):
        paper["semantic_similarity"] = round(
            float(score), 4
        )

    return sorted(
        papers,
        key=lambda paper: paper["semantic_similarity"],
        reverse=True
    )


def main():
    candidate_text = get_candidate_text()

    print("Loading candidate research paper...")
    print("Searching OpenAlex for related papers...")

    try:
        papers = search_openalex(CANDIDATE_TITLE)
        papers = filter_papers(papers, CANDIDATE_TITLE)

        print(f"Unique papers found: {len(papers)}")
        print("Ranking papers by semantic relevance...")

        papers = rank_by_relevance(candidate_text, papers)

    except Exception as error:
        print("\nLiterature search or ranking failed.")
        print("Check your internet connection and try again.")
        print(f"Details: {error}")
        return

    top_papers = papers[:TOP_RESULTS]

    result = {
        "candidate_title": CANDIDATE_TITLE,
        "search_query": CANDIDATE_TITLE,
        "results_count": len(papers),
        "ranking_method": "Sentence Transformer cosine similarity",
        "model": MODEL_NAME,
        "top_relevant_papers": top_papers
    }

    OUTPUT_FILE.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\nTOP RELEVANT RESEARCH PAPERS")

    for number, paper in enumerate(top_papers, start=1):
        print(f"\n{number}. {paper['title']}")
        print(f"   Year: {paper['year']}")
        print(
            "   Relevance similarity: "
            f"{paper['semantic_similarity']:.4f}"
        )
        print(f"   Citations: {paper['cited_by_count']}")
        print(f"   DOI: {paper['doi']}")

    print(f"\nSaved report data to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()