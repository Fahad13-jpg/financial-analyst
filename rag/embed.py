"""EMBED: turn text into numbers that represent its meaning.

Uses a small open model on the CPU. Gemini's free tier allows about 1,000 embeddings a day,
which is too few for several reports plus every visitor's questions.
"""
import os
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np

MODEL = "BAAI/bge-small-en-v1.5"  # about 70 MB, downloaded once
FOLDER = Path(__file__).parent.parent / "data" / "models"
if os.getenv("VERCEL"):  # only /tmp can be written there
    FOLDER = Path("/tmp/models")
QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "  # this model expects it

# Plain HTTP download: the newer Xet downloader stalled on a slow connection.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding

    return TextEmbedding(MODEL, cache_dir=str(FOLDER))


def embed_documents(title: str, texts: list[str]) -> Iterator[np.ndarray]:
    """Yields one vector per text. The title is added because pages rarely name the company."""
    return _model().embed([f"{title}\n{text}" for text in texts], batch_size=8)


def embed_question(question: str) -> np.ndarray:
    return next(iter(_model().embed([QUESTION_PREFIX + question])))
