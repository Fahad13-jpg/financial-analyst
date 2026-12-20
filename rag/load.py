"""Step 1 - LOAD: turn a PDF into text, remembering which page it came from."""
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Page:
    number: int  # position in the PDF, starting at 1 (what a PDF viewer shows)
    text: str


def load_pdf(path: Path) -> list[Page]:
    pages = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(Page(number, text))
    return pages
