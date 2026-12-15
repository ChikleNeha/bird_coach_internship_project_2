"""Embedder protocol + a dependency-free TF-IDF char-n-gram embedder.

The PRD recommends ``paraphrase-multilingual-MiniLM-L12-v2``; that model cannot be downloaded in the build sandbox, so
the default embedder is TF-IDF (char 2-4 grams, L2-normalised). ``SentenceTransformerEmbedder`` is a drop-in swap.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class Embedder(Protocol):
    def fit(self, texts: list[str]) -> Embedder: ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    def __init__(self) -> None:
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, lowercase=True)

    def fit(self, texts: list[str]) -> TfidfEmbedder:
        self.vec.fit(texts)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        x = self.vec.transform(texts).toarray().astype(np.float32)
        n = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.clip(n, 1e-9, None)  # L2 norm -> cosine == inner product


class SentenceTransformerEmbedder:  # pragma: no cover - needs the model download
    def __init__(self, name: str = "paraphrase-multilingual-MiniLM-L12-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.m = SentenceTransformer(name)

    def fit(self, texts: list[str]) -> SentenceTransformerEmbedder:
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.m.encode(texts, normalize_embeddings=True), dtype=np.float32)
