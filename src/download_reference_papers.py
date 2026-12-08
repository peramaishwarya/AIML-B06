
import json
import re
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

RESULTS_FILE = DATA / "discovered_papers.json"
PDF_DIR = DATA / "reference_papers"

MAX_FILE_SIZE = 30 * 1024 * 1024


def safe_filename(title):
    name = re.sub(r'[<>:"/\\|?*]', "", title)
    name = re.sub(r"\s+", "_", name).strip("._")
    return name[:100] + ".pdf"


def download_pdf(paper):
    title = paper.get("title", "Untitled")
    url = paper.get("oa_url")

    if not url:
        print(f"Skipped (no open-access URL): {title}")
        return False

    if urlparse(url).scheme not in ("http", "https"):
        print(f"Skipped (unsupported URL): {title}")
        return False

    filename = safe_filename(title)
    destination = PDF_DIR / filename

    if destination.exists():
        print(f"Already downloaded: {filename}")
        return False

    request = Request(
        url,
        headers={
            "User-Agent": "ResearchNoveltyAssessment/1.0"
        }
    )

    try:
        with urlopen(request, timeout=30) as response:
            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()

            content = response.read(MAX_FILE_SIZE + 1)

        if len(content) > MAX_FILE_SIZE:
            print(f"Skipped (file too large): {title}")
            return False

        if not content.startswith(b"%PDF-"):
            print(
                f"Skipped (URL did not return a PDF): {title}"
            )
            print(f"  Content type: {content_type or 'unknown'}")
            return False

        destination.write_bytes(content)
        print(f"Downloaded: {filename}")
        return True

    except Exception as error:
        print(f"Download failed: {title}")
        print(f"  Reason: {error}")
        return False


def main():
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    if not RESULTS_FILE.exists():
        print("Run literature_search.py first.")
        return

    with open(RESULTS_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    papers = data.get(
        "top_relevant_papers",
        data.get("papers", [])
    )

    downloaded = 0

    for paper in papers:
        if download_pdf(paper):
            downloaded += 1

    print(f"\nNew PDFs downloaded: {downloaded}")
    print(f"Reference PDF folder: {PDF_DIR}")
    print("Existing reference PDFs have been preserved.")


if __name__ == "__main__":
    main()