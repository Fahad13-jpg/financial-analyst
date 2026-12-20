"""Step 2 - CHUNK: cut pages into overlapping pieces small enough to search."""
from dataclasses import dataclass

from rag.load import Page


@dataclass
class Chunk:
    doc: str  # document id, e.g. "AMD_2022_10K"
    page: int
    text: str


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split into pieces of at most `size` characters, cutting at line breaks or spaces."""
    if not 0 <= overlap < size // 2:
        raise ValueError("overlap must be at least 0 and less than half of size")
    text = text.strip()
    pieces = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Prefer a natural cut, but only in the second half so pieces stay large
            # enough that the next one always moves forward.
            middle = start + size // 2
            cut = text.rfind("\n", middle, end)
            if cut == -1:
                cut = text.rfind(" ", middle, end)
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = end - overlap
    return pieces


def chunk_pages(doc: str, pages: list[Page], size: int = 1500, overlap: int = 200) -> list[Chunk]:
    """Chunk each page separately, so every chunk has exactly one page to cite."""
    return [
        Chunk(doc, page.number, piece)
        for page in pages
        for piece in split_text(page.text, size, overlap)
    ]
