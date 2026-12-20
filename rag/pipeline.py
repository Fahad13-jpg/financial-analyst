"""The whole system in one place, used by the command line, the evaluation and the web app."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from rag import gemini
from rag.answer import SYSTEM, build_prompt, unsupported_citations
from rag.chunk import Chunk, chunk_pages
from rag.embed import MODEL, embed_documents, embed_question
from rag.index import VectorIndex
from rag.load import load_pdf
from rag.rerank import rerank_scores
from rag.rewrite import search_queries
from rag.search import Retriever

DATA = Path(__file__).parent.parent / "data"
INDEX = DATA / "index" / "filings"
CACHE = DATA / "index" / "cache"


@dataclass
class Answer:
    text: str
    chunks: list[Chunk]
    unsupported: list[str]


def load_documents() -> list[dict]:
    return json.loads((DATA / "documents.json").read_text(encoding="utf-8"))


def embed_report(document: dict, chunks: list[Chunk]) -> np.ndarray:
    """Embed one report, or reuse its saved vectors when neither text nor model changed."""
    texts = [chunk.text for chunk in chunks]
    key = hashlib.sha256(json.dumps([MODEL, document["title"], texts]).encode()).hexdigest()[:16]
    file = CACHE / f"{document['id']}-{key}.npy"
    if file.exists():
        return np.load(file)
    vectors = []
    for vector in embed_documents(document["title"], texts):
        vectors.append(vector)
        if len(vectors) % 50 == 0:
            print(f"  embedded {len(vectors)}/{len(texts)}", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(file, np.vstack(vectors))
    return np.vstack(vectors)


def ingest() -> None:
    """Load, chunk and embed every report, then save one searchable index."""
    chunks, vectors = [], []
    for document in load_documents():
        pages = load_pdf(DATA / "pdfs" / f"{document['id']}.pdf")
        found = chunk_pages(document["id"], pages)
        print(f"{document['label']}: {len(pages)} pages, {len(found)} chunks", flush=True)
        chunks += found
        vectors.append(embed_report(document, found))
    VectorIndex(chunks, np.vstack(vectors)).save(INDEX)
    print(f"Saved {len(chunks)} chunks to {INDEX}")


class Pipeline:
    def __init__(self):
        if not (INDEX / "chunks.json").exists():
            raise SystemExit("No index yet. Run: python main.py ingest")
        self.documents = load_documents()
        self.labels = {document["id"]: document["label"] for document in self.documents}
        self.retriever = Retriever(VectorIndex.load(INDEX), self.documents, embed_question, rerank_scores)

    def search(
        self,
        question: str,
        k: int,
        mode: str,
        doc: str | None = None,
        generate: Callable[[str, str], str] = gemini.generate,
    ) -> list[Chunk]:
        return self.retriever.search(question, k, mode, doc, plan=lambda q: search_queries(q, generate))

    def ask(
        self,
        question: str,
        k: int = 5,
        mode: str = "planned",
        doc: str | None = None,
        generate: Callable[[str, str], str] = gemini.generate,
    ) -> Answer:
        chunks = self.search(question, k, mode, doc, generate)
        text = generate(SYSTEM, build_prompt(question, chunks, self.labels))
        return Answer(text, chunks, unsupported_citations(text, chunks, self.labels))
