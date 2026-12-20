"""STORE: keep chunks with their vectors, and compare vectors by meaning."""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rag.chunk import Chunk


def cosine_similarity(query: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """1 = same direction (same meaning), 0 = unrelated."""
    return (vectors @ query) / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query))


class VectorIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        self.chunks = chunks
        self.vectors = vectors

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        # Half precision halves the file. In a check, the top 10 was identical for 272 of 274 chunks.
        np.save(folder / "vectors.npy", self.vectors.astype(np.float16))
        rows = [asdict(chunk) for chunk in self.chunks]
        (folder / "chunks.json").write_text(json.dumps(rows), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "VectorIndex":
        rows = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        return cls([Chunk(**row) for row in rows], np.load(folder / "vectors.npy").astype(np.float32))
