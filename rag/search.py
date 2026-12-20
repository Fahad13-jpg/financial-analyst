"""RETRIEVE: find the chunks most likely to hold the answer.

dense    meaning only
keyword  exact words only (BM25)
hybrid   both, merged
rerank   hybrid, then a second model reorders the best candidates (slow on a small CPU)
planned  hybrid in the named company's report, plus extra searches suggested by the AI (default)
"""
from typing import Callable

import numpy as np

from rag.chunk import Chunk
from rag.index import VectorIndex, cosine_similarity
from rag.keyword import KeywordIndex
from rag.rewrite import named_reports

MODES = ("dense", "keyword", "hybrid", "rerank", "planned")
CANDIDATES = 30  # how many chunks each search passes on to be merged
RERANKED = 10  # how many merged chunks the reranker reads
PER_QUERY = 2  # how many new chunks each planned search adds


def fuse(rankings: list[list[int]], constant: int = 60) -> list[int]:
    """Reciprocal rank fusion: chunks that rank high in several lists come first.

    It uses positions only, because scores from different searches are not comparable.
    """
    points: dict[int, float] = {}
    for ranking in rankings:
        for rank, position in enumerate(ranking, start=1):
            points[position] = points.get(position, 0) + 1 / (constant + rank)
    return sorted(points, key=lambda position: -points[position])


class Retriever:
    def __init__(
        self,
        index: VectorIndex,
        documents: list[dict],
        embed_question: Callable[[str], np.ndarray],
        rerank: Callable[[str, list[str]], list[float]],
    ):
        self.index = index
        self.documents = documents
        self.titles = {document["id"]: document["title"] for document in documents}
        self.embed_question = embed_question
        self.rerank = rerank
        self.docs = np.array([chunk.doc for chunk in index.chunks])
        self.keywords = KeywordIndex([self._with_title(chunk) for chunk in index.chunks])

    def _with_title(self, chunk: Chunk) -> str:
        """A page rarely repeats the company name, so add the report title to each chunk."""
        return f"{self.titles[chunk.doc]}\n{chunk.text}"

    def _top(self, scores: np.ndarray, docs: list[str]) -> list[int]:
        if docs:
            scores = np.where(np.isin(self.docs, docs), scores, 0)
        return [int(i) for i in np.argsort(-scores, kind="stable")[:CANDIDATES] if scores[i] > 0]

    def _ranking(self, query: str, docs: list[str], mode: str = "hybrid") -> list[int]:
        rankings = []
        if mode != "keyword":
            similarity = cosine_similarity(self.embed_question(query), self.index.vectors)
            rankings.append(self._top(similarity, docs))
        if mode != "dense":
            rankings.append(self._top(self.keywords.scores(query), docs))
        return fuse(rankings)

    def search(
        self,
        question: str,
        k: int = 5,
        mode: str = "hybrid",
        doc: str | None = None,
        plan: Callable[[str], list[str]] | None = None,
    ) -> list[Chunk]:
        """The best k chunks. "planned" needs `plan` and can add a few more. `doc` limits it to one report."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        docs = [doc] if doc else []
        if mode == "planned" and not docs:
            docs = named_reports(question, self.documents)

        if mode == "planned":
            return self._planned_search(question, k, docs, plan(question))
        order = self._ranking(question, docs, mode)
        if mode == "rerank":
            order = order[:RERANKED]
            scores = self.rerank(question, [self._with_title(self.index.chunks[i]) for i in order])
            order = [i for _, i in sorted(zip(scores, order), key=lambda pair: -pair[0])]
        return [self.index.chunks[i] for i in order[:k]]

    def _planned_search(self, question: str, k: int, docs: list[str], queries: list[str]) -> list[Chunk]:
        """Add to the question's own results instead of mixing: merging pushed good ones down.

        When several companies are named, each is searched separately, so that one company
        cannot take every place.
        """
        groups = [[doc] for doc in docs] if len(docs) > 1 else [docs]
        own_results = max(k // len(groups), 3) if len(groups) > 1 else k
        per_query = PER_QUERY if len(groups) == 1 else 1
        chosen: list[int] = []
        for group in groups:
            chosen += self._ranking(question, group)[:own_results]
            for query in queries:
                new = [i for i in self._ranking(query, group) if i not in chosen]
                chosen += new[:per_query]
        return [self.index.chunks[i] for i in chosen]
