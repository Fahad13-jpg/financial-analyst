"""Reranking: a small model reads the question and each chunk together, then reorders them.

Runs on the CPU with no API key. It is too slow for every chunk, so it only sees the
best candidates from the fast searches.
"""
from functools import lru_cache

from rag.embed import FOLDER

MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # about 90 MB, downloaded once


@lru_cache(maxsize=1)
def _model():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(MODEL, cache_dir=str(FOLDER))


def rerank_scores(question: str, texts: list[str]) -> list[float]:
    return list(_model().rerank(question, texts, batch_size=8))
