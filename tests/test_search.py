import numpy as np
import pytest

from rag.chunk import Chunk
from rag.index import VectorIndex
from rag.keyword import KeywordIndex, tokenize
from rag.rewrite import named_reports, search_queries
from rag.search import Retriever, fuse

CHUNKS = [
    Chunk("AMD", 1, "revenue rose on EPYC processors"),
    Chunk("AMD", 2, "employees and culture"),
    Chunk("BA", 3, "revenue rose on 737 deliveries"),
]
DOCUMENTS = [
    {"id": "AMD", "title": "AMD 2022", "names": ["amd"]},
    {"id": "BA", "title": "Boeing 2022", "names": ["boeing"]},
]
VECTORS = np.array([[1, 0.1], [0.1, 1], [1, 0.2]], dtype=np.float32)


def retriever(rerank=None):
    return Retriever(
        VectorIndex(CHUNKS, VECTORS),
        DOCUMENTS,
        embed_question=lambda q: np.array([1, 0], dtype=np.float32),
        rerank=rerank or (lambda q, texts: pytest.fail("rerank should not run")),
    )


def test_numbers_stay_whole():
    assert tokenize("The $23,601 rose 4.5%.") == ["23,601", "rose", "4.5"]


def test_rare_words_win():
    scores = KeywordIndex(["revenue revenue", "revenue xilinx", "revenue"]).scores("revenue xilinx")
    assert scores.argmax() == 1


def test_keyword_search_uses_the_company_name():
    assert retriever().search("Boeing revenue", k=1, mode="keyword")[0].doc == "BA"


def test_fusion_rewards_agreement():
    assert fuse([[1, 2, 3], [4, 2, 5]])[0] == 2


def test_filter_never_returns_another_report():
    for mode in ("dense", "keyword", "hybrid"):
        found = retriever().search("revenue", mode=mode, doc="BA")
        assert found and {chunk.doc for chunk in found} == {"BA"}


def test_reranker_has_the_last_word():
    found = retriever(lambda q, texts: [float("737" in text) for text in texts]).search("revenue rose", mode="rerank")
    assert found[0].page == 3


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        retriever().search("x", mode="magic")


def test_planned_search_adds_without_losing_the_best():
    plain = retriever().search("AMD revenue", k=1, mode="hybrid", doc="AMD")
    planned = retriever().search("AMD revenue", k=1, mode="planned", plan=lambda q: ["employees", "employees"])
    assert planned[0] == plain[0]
    assert [chunk.page for chunk in planned] == [1, 2]  # new chunk added once, Boeing left out


def test_named_reports():
    assert named_reports("Compare AMD and Boeing's margins", DOCUMENTS) == ["AMD", "BA"]
    assert named_reports("What was Intel's revenue?", DOCUMENTS) == []
    assert named_reports("amdahl's law", DOCUMENTS) == []


def test_search_queries_are_cleaned_and_limited():
    reply = "- Balance sheet\n\n* Cash flows\n\"Notes\"\nFourth"
    assert search_queries("q", lambda system, prompt: reply) == ["Balance sheet", "Cash flows", "Notes"]


def test_comparison_gives_every_company_a_place():
    found = retriever().search("Compare AMD and Boeing revenue", k=1, mode="planned", plan=lambda q: [])
    assert {chunk.doc for chunk in found} == {"AMD", "BA"}
