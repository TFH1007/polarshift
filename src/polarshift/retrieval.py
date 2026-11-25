"""Embeddings and vector search: the "R" in RAG.

An embedding model turns a piece of text into a list of numbers (a vector) such that texts
with similar meaning get similar vectors. To find replies similar to a query we embed the
query and pick the stored vectors with the highest cosine similarity.

The example pool is small (75 hand-labeled replies).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalised vectors."""
        ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.where(norms == 0, 1.0, norms)).astype(np.float32)


class SentenceTransformerEmbedder:
    """Real embeddings from a small open model; runs on a laptop CPU or Apple GPU (MPS).

    Requires ``pip install 'polarshift[rag]'``. The model downloads once (~130 MB).
    """

    def __init__(self, model: str = DEFAULT_EMBED_MODEL, batch_size: int = 64) -> None:
        from sentence_transformers import SentenceTransformer

        self.name = model
        self.batch_size = batch_size
        self._model = SentenceTransformer(model)

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32)


class HashingEmbedder:
    """Dependency-free stand-in: hashes words into a fixed-size vector.

    It only captures word overlap, not meaning, so it is for tests and offline smoke runs,
    never for real results.
    """

    _TOKEN = re.compile(r"[a-z0-9']+")

    def __init__(self, dim: int = 512) -> None:
        self.name = f"hashing-{dim}"
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in self._TOKEN.findall(text.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                m[i, h % self.dim] += 1.0
        return _normalize(m)


def make_embedder(kind: str = "sentence-transformers", model: str = DEFAULT_EMBED_MODEL):
    if kind == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(model)


class VectorIndex:
    """Rows of a DataFrame plus one embedding per row, searchable by cosine similarity."""

    def __init__(self, rows: pd.DataFrame, vectors: np.ndarray, embedder_name: str) -> None:
        if len(rows) != len(vectors):
            raise ValueError("rows and vectors must have the same length")
        self.rows = rows.reset_index(drop=True)
        self.vectors = vectors.astype(np.float32)
        self.embedder_name = embedder_name

    @classmethod
    def build(cls, rows: pd.DataFrame, embedder: Embedder, text_col: str = "text") -> VectorIndex:
        return cls(rows, embedder.encode(rows[text_col].tolist()), embedder.name)

    def search(
        self,
        query_vec: np.ndarray,
        k: int = 5,
        exclude_ids: set[str] | None = None,
        mask: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Top-``k`` rows by cosine similarity, best first, with a ``similarity`` column.

        ``exclude_ids`` drops rows by id (guards against a reply retrieving itself).
        ``mask`` is a boolean array that pre-filters rows (e.g. only 2016, only one subreddit).
        """
        sims = self.vectors @ query_vec.reshape(-1)
        allowed = np.ones(len(sims), dtype=bool) if mask is None else mask.copy()
        if exclude_ids and "id" in self.rows:
            allowed &= ~self.rows["id"].isin(exclude_ids).to_numpy()
        sims = np.where(allowed, sims, -np.inf)
        k = min(k, int(allowed.sum()))
        if k == 0:
            return self.rows.iloc[0:0].assign(similarity=[])
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return self.rows.iloc[top].assign(similarity=sims[top]).reset_index(drop=True)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "vectors.npy", self.vectors)
        self.rows.to_parquet(path / "rows.parquet", index=False)
        (path / "embedder.txt").write_text(self.embedder_name)

    @classmethod
    def load(cls, path: str | Path) -> VectorIndex:
        path = Path(path)
        return cls(
            pd.read_parquet(path / "rows.parquet"),
            np.load(path / "vectors.npy"),
            (path / "embedder.txt").read_text().strip(),
        )
