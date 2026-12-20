import numpy as np
import pytest

from rag import pipeline
from rag.answer import build_prompt, unsupported_citations
from rag.chunk import Chunk, chunk_pages, split_text
from rag.index import VectorIndex
from rag.load import Page

LABELS = {"AMD": "AMD 2022", "BA": "Boeing 2022"}


def test_chunks_respect_size_and_lose_no_words():
    words = [f"word{i}" for i in range(2000)]
    pieces = split_text(" ".join(words), size=300, overlap=50)
    assert all(len(piece) <= 300 for piece in pieces)
    joined = " ".join(pieces).split()
    assert all(word in joined for word in words)


def test_neighbouring_chunks_overlap():
    first, second = split_text("a" * 100 + " " + "b" * 60, size=120, overlap=20)[:2]
    assert first[-10:] in second


def test_text_without_spaces_still_splits():
    assert len(split_text("x" * 1000, size=100, overlap=20)) > 1


def test_bad_overlap_is_rejected():
    with pytest.raises(ValueError):
        split_text("hello", size=100, overlap=50)


def test_chunks_keep_their_report_and_page():
    chunks = chunk_pages("AMD", [Page(3, "first"), Page(7, "second")])
    assert chunks == [Chunk("AMD", 3, "first"), Chunk("AMD", 7, "second")]


def test_index_survives_saving(tmp_path):
    index = VectorIndex([Chunk("AMD", 1, "cats")], np.array([[0, 1]], dtype=np.float32))
    index.save(tmp_path)
    loaded = VectorIndex.load(tmp_path)
    assert loaded.chunks == index.chunks and (loaded.vectors == index.vectors).all()


def test_vectors_are_reused_until_the_text_changes(tmp_path, monkeypatch):
    calls = []

    def fake_embed(title, texts):
        calls.append(len(texts))
        return (np.array([i, 1.0]) for i, _ in enumerate(texts))

    monkeypatch.setattr(pipeline, "CACHE", tmp_path)
    monkeypatch.setattr(pipeline, "embed_documents", fake_embed)
    document = {"id": "AMD", "title": "AMD 2022"}
    chunks = [Chunk("AMD", 1, "a"), Chunk("AMD", 1, "b")]
    first = pipeline.embed_report(document, chunks)
    assert (pipeline.embed_report(document, chunks) == first).all() and calls == [2]
    pipeline.embed_report(document, chunks + [Chunk("AMD", 2, "c")])
    assert calls == [2, 3]


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("Up 44% [AMD 2022, p. 12].", []),
        ("Up [AMD 2022, p. 12, 98] and [AMD 2022, pp. 12-97]", ["AMD 2022, p. 97", "AMD 2022, p. 98"]),
        ("Right page, wrong company [Boeing 2022, p. 12]", ["Boeing 2022, p. 12"]),
        ("Two at once [AMD 2022, p. 12; Boeing 2022, p. 5]", ["Boeing 2022, p. 5"]),
    ],
)
def test_invented_citations_are_caught(answer, expected):
    assert unsupported_citations(answer, [Chunk("AMD", 12, "text")], LABELS) == expected


def test_prompt_names_the_company():
    assert "AMD 2022, p. 12" in build_prompt("Why?", [Chunk("AMD", 12, "text")], LABELS)
