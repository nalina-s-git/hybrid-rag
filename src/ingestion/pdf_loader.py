"""Step 1-2: PDF-la irundhu page by page text edukkum."""
from pathlib import Path

from pypdf import PdfReader


def load_pdf(path: str) -> list[dict]:
    reader = PdfReader(path)
    name = Path(path).name
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"text": text, "source": name, "page": number})
    if not pages:
        raise ValueError(f"{name}: text edhuvum kedaikkala. Scanned PDF-na OCR venum.")
    return pages
